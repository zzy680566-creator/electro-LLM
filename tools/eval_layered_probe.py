#!/usr/bin/env python3
"""Compare baseline and layered retrieval on troubleshooting-focused probes."""

from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
from pathlib import Path
from typing import Iterable

try:
    from annotate_evidence_layers import annotate_item
    from vector_store import (
        cosine_similarity,
        create_embedder,
        lexical_overlap,
        load_store_info,
        second_stage_rerank_score,
        tokenize,
    )
except ModuleNotFoundError:
    from tools.annotate_evidence_layers import annotate_item
    from tools.vector_store import (
        cosine_similarity,
        create_embedder,
        lexical_overlap,
        load_store_info,
        second_stage_rerank_score,
        tokenize,
    )


DEFAULT_PROBE = "data/eval/layering/troubleshooting_probe.jsonl"
DEFAULT_BASELINE_DB = "data/vector/rag_mainline_literature_candidate_bge.sqlite3"
DEFAULT_LAYERED_DB = "data/vector/rag_mainline_literature_layered_candidate_bge.sqlite3"
DEFAULT_OUT = "data/eval/layering/troubleshooting_probe_results.jsonl"
DEFAULT_REPORT = "data/eval/layering/troubleshooting_probe_report.md"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate layered troubleshooting retrieval against baseline.")
    parser.add_argument("--probe", default=DEFAULT_PROBE)
    parser.add_argument("--baseline-db", default=DEFAULT_BASELINE_DB)
    parser.add_argument("--layered-db", default=DEFAULT_LAYERED_DB)
    parser.add_argument("--provider", default="local-bge-m3", choices=["hash", "openai-compatible", "local-bge-m3"])
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=60)
    parser.add_argument("--vector-weight", type=float, default=0.6)
    parser.add_argument("--keyword-weight", type=float, default=0.4)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--report", default=DEFAULT_REPORT)
    args = parser.parse_args()

    probes = list(read_jsonl(Path(args.probe)))
    baseline_rows, baseline_info = load_chunks(Path(args.baseline_db))
    layered_rows, layered_info = load_chunks(Path(args.layered_db))
    dimensions = int(layered_info.get("dimensions") or baseline_info.get("dimensions") or 384)
    embedder = create_embedder(args.provider, dimensions=dimensions)

    results = []
    for probe in probes:
        baseline = evaluate_probe(
            probe,
            baseline_rows,
            embedder,
            top_k=args.top_k,
            candidate_k=args.candidate_k,
            vector_weight=args.vector_weight,
            keyword_weight=args.keyword_weight,
        )
        layered = evaluate_probe(
            probe,
            layered_rows,
            embedder,
            top_k=args.top_k,
            candidate_k=args.candidate_k,
            vector_weight=args.vector_weight,
            keyword_weight=args.keyword_weight,
        )
        results.append({"probe": probe, "baseline": baseline, "layered": layered})

    write_jsonl(Path(args.out), results)
    write_report(Path(args.report), results, args)
    summary = summarize_comparison(results)
    print(f"Questions: {summary['questions']}")
    print(f"Baseline avg layer coverage: {summary['baseline_avg_layer_coverage']:.3f}")
    print(f"Layered avg layer coverage: {summary['layered_avg_layer_coverage']:.3f}")
    print(f"Baseline avg term coverage: {summary['baseline_avg_term_coverage']:.3f}")
    print(f"Layered avg term coverage: {summary['layered_avg_term_coverage']:.3f}")
    print(f"Layer wins: {summary['layered_layer_wins']} layered / {summary['baseline_layer_wins']} baseline")
    print(f"Term wins: {summary['layered_term_wins']} layered / {summary['baseline_term_wins']} baseline")
    print(f"Report: {args.report}")


def evaluate_probe(
    probe: dict,
    rows: list[dict],
    embedder,
    top_k: int,
    candidate_k: int,
    vector_weight: float,
    keyword_weight: float,
) -> dict:
    question = str(probe.get("question") or "").strip()
    query_vector = embedder.embed([question])[0]
    query_tokens = set(tokenize(question))
    scored = []
    for row in rows:
        vector_score = cosine_similarity(query_vector, row["embedding"])
        keyword_score = lexical_overlap(query_tokens, row["text"])
        base_score = vector_weight * vector_score + keyword_weight * keyword_score
        rerank_score, reasons = second_stage_rerank_score(
            question,
            row["text"],
            row["metadata"],
            base_score,
            vector_score,
            keyword_score,
        )
        scored.append((rerank_score, base_score, vector_score, keyword_score, reasons, row))
    scored.sort(key=lambda item: item[0], reverse=True)
    top = scored[: max(top_k, candidate_k)]
    reranked = top[:top_k]

    details = [top_detail(index, item) for index, item in enumerate(reranked, start=1)]
    expected_layers = list(probe.get("expected_layers") or [])
    expected_terms = list(probe.get("expected_terms") or [])
    return {
        "top_details": details,
        "layer_coverage": expected_layer_coverage(expected_layers, details),
        "term_hits": expected_term_hits(expected_terms, details),
        "first_fix_rank": first_layer_rank("fix", details),
        "first_cause_rank": first_layer_rank("cause", details),
        "first_symptom_rank": first_layer_rank("symptom", details),
    }


def top_detail(rank: int, item: tuple) -> dict:
    rerank_score, base_score, vector_score, keyword_score, reasons, row = item
    metadata = row["metadata"]
    analysis_layers = analysis_layers_for_row(row)
    return {
        "rank": rank,
        "chunk_id": row["chunk_id"],
        "title": row["title"],
        "doi": metadata.get("doi", ""),
        "chunk_type": metadata.get("chunk_type", ""),
        "stored_layers": list(metadata.get("evidence_layers") or []),
        "analysis_layers": analysis_layers,
        "score": round(rerank_score, 6),
        "base_score": round(base_score, 6),
        "vector_score": round(vector_score, 6),
        "keyword_score": round(keyword_score, 6),
        "rerank_reasons": reasons,
        "text_preview": preview(row["text"], 360),
    }


def analysis_layers_for_row(row: dict) -> list[str]:
    metadata = row.get("metadata") or {}
    if metadata.get("evidence_layers"):
        return list(metadata.get("evidence_layers") or [])
    item = {
        "chunk_id": row.get("chunk_id", ""),
        "title": row.get("title", ""),
        "text": row.get("text", ""),
        "metadata": metadata,
    }
    return list((annotate_item(item).get("metadata") or {}).get("evidence_layers") or [])


def expected_layer_coverage(expected_layers: list[str], details: list[dict]) -> dict:
    expected = {str(layer) for layer in expected_layers if layer}
    observed = set()
    for detail in details:
        observed.update(str(layer) for layer in detail.get("analysis_layers") or [])
    matched = sorted(expected.intersection(observed))
    coverage = len(matched) / len(expected) if expected else 1.0
    return {"matched_layers": matched, "coverage": coverage}


def expected_term_hits(expected_terms: list[str], details: list[dict]) -> dict:
    expected = [normalize_term(term) for term in expected_terms if normalize_term(term)]
    text = normalize_term(" ".join(str(detail.get("text_preview") or "") for detail in details))
    matched = sorted({term for term in expected if term in text})
    coverage = len(matched) / len(set(expected)) if expected else 1.0
    return {"matched_terms": matched, "coverage": coverage}


def first_layer_rank(layer: str, details: list[dict]) -> int | None:
    for detail in details:
        if layer in set(detail.get("analysis_layers") or []):
            return int(detail["rank"])
    return None


def summarize_comparison(results: list[dict]) -> dict:
    questions = len(results)
    baseline_layer = [float(row["baseline"]["layer_coverage"]["coverage"]) for row in results]
    layered_layer = [float(row["layered"]["layer_coverage"]["coverage"]) for row in results]
    baseline_terms = [float(row["baseline"]["term_hits"]["coverage"]) for row in results]
    layered_terms = [float(row["layered"]["term_hits"]["coverage"]) for row in results]
    return {
        "questions": questions,
        "baseline_avg_layer_coverage": avg(baseline_layer),
        "layered_avg_layer_coverage": avg(layered_layer),
        "baseline_avg_term_coverage": avg(baseline_terms),
        "layered_avg_term_coverage": avg(layered_terms),
        "layered_layer_wins": sum(1 for b, l in zip(baseline_layer, layered_layer) if l > b),
        "baseline_layer_wins": sum(1 for b, l in zip(baseline_layer, layered_layer) if b > l),
        "layered_term_wins": sum(1 for b, l in zip(baseline_terms, layered_terms) if l > b),
        "baseline_term_wins": sum(1 for b, l in zip(baseline_terms, layered_terms) if b > l),
    }


def write_report(path: Path, results: list[dict], args: argparse.Namespace) -> None:
    summary = summarize_comparison(results)
    lines = [
        "# Troubleshooting Probe Report",
        "",
        f"- Probe: `{args.probe}`",
        f"- Baseline DB: `{args.baseline_db}`",
        f"- Layered DB: `{args.layered_db}`",
        f"- Questions: {summary['questions']}",
        "",
        "## Summary",
        "",
        "| Metric | Baseline | Layered |",
        "|---|---:|---:|",
        f"| Avg expected-layer coverage | {summary['baseline_avg_layer_coverage']:.3f} | {summary['layered_avg_layer_coverage']:.3f} |",
        f"| Avg expected-term coverage | {summary['baseline_avg_term_coverage']:.3f} | {summary['layered_avg_term_coverage']:.3f} |",
        f"| Per-question layer wins | {summary['baseline_layer_wins']} | {summary['layered_layer_wins']} |",
        f"| Per-question term wins | {summary['baseline_term_wins']} | {summary['layered_term_wins']} |",
        "",
        "## Per Question",
        "",
        "| ID | Expected Layers | Baseline Layers | Layered Layers | Baseline Terms | Layered Terms | First Fix B/L | First Cause B/L |",
        "|---|---|---|---|---:|---:|---|---|",
    ]
    for row in results:
        probe = row["probe"]
        baseline = row["baseline"]
        layered = row["layered"]
        lines.append(
            "| {id} | {expected} | {b_layers} ({b_cov:.2f}) | {l_layers} ({l_cov:.2f}) | {b_terms:.2f} | {l_terms:.2f} | {b_fix}/{l_fix} | {b_cause}/{l_cause} |".format(
                id=md_cell(str(probe.get("id") or "")),
                expected=md_cell(", ".join(probe.get("expected_layers") or [])),
                b_layers=md_cell(", ".join(baseline["layer_coverage"]["matched_layers"])),
                b_cov=baseline["layer_coverage"]["coverage"],
                l_layers=md_cell(", ".join(layered["layer_coverage"]["matched_layers"])),
                l_cov=layered["layer_coverage"]["coverage"],
                b_terms=baseline["term_hits"]["coverage"],
                l_terms=layered["term_hits"]["coverage"],
                b_fix=baseline["first_fix_rank"] or "-",
                l_fix=layered["first_fix_rank"] or "-",
                b_cause=baseline["first_cause_rank"] or "-",
                l_cause=layered["first_cause_rank"] or "-",
            )
        )

    lines.extend(["", "## Top Results", ""])
    for row in results:
        probe = row["probe"]
        lines.extend(["", f"### {probe.get('id', '')}", "", f"> {probe.get('question', '')}", ""])
        for label in ("baseline", "layered"):
            lines.append(f"**{label.title()} Top 3**")
            lines.append("")
            for detail in row[label]["top_details"][:3]:
                lines.append(
                    "- #{rank} `{chunk_type}` layers=`{layers}` score={score:.4f} doi=`{doi}` reasons=`{reasons}`  \n  {title}  \n  {preview}".format(
                        rank=detail["rank"],
                        chunk_type=detail["chunk_type"],
                        layers=",".join(detail["analysis_layers"]),
                        score=detail["score"],
                        doi=detail["doi"],
                        reasons=",".join(detail["rerank_reasons"][:5]),
                        title=md_inline(detail["title"]),
                        preview=md_inline(detail["text_preview"]),
                    )
                )
            lines.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_chunks(db_path: Path) -> tuple[list[dict], dict[str, str]]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        info = load_store_info(conn)
        rows = []
        for row in conn.execute("SELECT * FROM chunks"):
            metadata = json.loads(row["metadata_json"] or "{}")
            metadata.setdefault("title", str(row["title"] or ""))
            rows.append(
                {
                    "chunk_id": row["chunk_id"],
                    "title": row["title"],
                    "text": row["text"],
                    "metadata": metadata,
                    "embedding": json.loads(row["embedding"]),
                }
            )
        return rows, info
    finally:
        conn.close()


def read_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSONL at line {line_number}: {error}") from error
            if not isinstance(value, dict):
                raise ValueError(f"JSONL line {line_number} is not an object")
            yield value


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def normalize_term(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").lower()).strip()


def preview(text: str, limit: int) -> str:
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    return cleaned if len(cleaned) <= limit else cleaned[: limit - 3].rstrip() + "..."


def avg(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def md_cell(text: str) -> str:
    return str(text or "").replace("|", "\\|")


def md_inline(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).replace("`", "'")


if __name__ == "__main__":
    main()
