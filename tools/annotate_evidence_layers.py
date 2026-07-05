#!/usr/bin/env python3
"""Annotate electrophoresis RAG chunks with troubleshooting evidence layers."""

from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path
from typing import Iterable


LAYERS = ("symptom", "cause", "fix", "parameter")

LAYER_PATTERNS = {
    "symptom": [
        r"\bsmears?\b",
        r"\bsmearing\b",
        r"\bdiffuse\s+bands?\b",
        r"\bweak\s+bands?\b",
        r"\bno\s+bands?\b",
        r"\bsmiling\b",
        r"\bstreaking\b",
        r"\bdistorted\s+bands?\b",
        r"\bpoor\s+resolution\b",
        r"\bhigh\s+background\b",
        r"\bmigration\s+shift\b",
        r"\btailing\b",
        r"\u6761\u5e26\u62d6\u5c3e",
        r"\u5f25\u6563",
        r"\u65e0\u6761\u5e26",
        r"\u5f31\u5e26",
        r"\u80cc\u666f\u9ad8",
    ],
    "cause": [
        r"\bbecause\b",
        r"\bdue\s+to\b",
        r"\bcaused?\s+by\b",
        r"\battributed\s+to\b",
        r"\bresult(?:s|ed)?\s+from\b",
        r"\boverload(?:ing)?\b",
        r"\bdegradation\b",
        r"\bsalt\b",
        r"\bionic\s+strength\b",
        r"\boverheating\b",
        r"\bjoule\s+heating\b",
        r"\bwrong\s+buffer\b",
        r"\bpolymeri[sz]ation\b",
        r"\baggregation\b",
        r"\bprotein\s+modifications?\b",
        r"\u539f\u56e0",
        r"\u5bfc\u81f4",
        r"\u7531\u4e8e",
        r"\u8fc7\u70ed",
        r"\u7f13\u51b2\u6db2\u9519\u8bef",
    ],
    "fix": [
        r"\btroubleshooting\b",
        r"\boptimi[sz]e\b",
        r"\boptimi[sz]ation\b",
        r"\breduce\s+voltage\b",
        r"\blower\s+current\b",
        r"\bchange\s+buffer\b",
        r"\bdesalt\b",
        r"\bdilute\s+sample\b",
        r"\breduce\s+loading\b",
        r"\bincrease\s+gel\s+percentage\b",
        r"\bfresh\s+buffer\b",
        r"\bprepare\s+fresh\s+gel\b",
        r"\badjust\s+running\s+time\b",
        r"\buse\s+tris-acetate\b",
        r"\bcorrect(?:s|ed|ing)?\b",
        r"\u89e3\u51b3",
        r"\u6392\u67e5",
        r"\u4f18\u5316",
        r"\u8c03\u6574",
        r"\u964d\u4f4e\u7535\u538b",
        r"\u6362\u7f13\u51b2\u6db2",
        r"\u8131\u76d0",
    ],
    "parameter": [
        r"\bvoltage\b",
        r"\bcurrent\b",
        r"\bbuffer\b",
        r"\bph\s*\d*(?:\.\d+)?\b",
        r"\bgel\s+concentration\b",
        r"\bacrylamide\b",
        r"\bagarose\b",
        r"\bsds\b",
        r"\btris\b",
        r"\bglycine\b",
        r"\btemperature\b",
        r"\bsample\s+buffer\b",
        r"\bloading\s+amount\b",
        r"\bmarker\b",
        r"\bmolecular\s+weight\b",
        r"\b\d+(?:\.\d+)?\s*(?:%|v|ma|kv|mm|cm|min|s|h|mm|m)\b",
        r"\u7535\u538b",
        r"\u7535\u6d41",
        r"\u7f13\u51b2\u6db2",
        r"\u80f6\u6d53\u5ea6",
        r"\u6e29\u5ea6",
        r"\u4e0a\u6837\u91cf",
    ],
}

CHUNK_TYPE_LAYER_HINTS = {
    "method_evidence": ("parameter", 0.6, "chunk_type:method_evidence"),
    "methods": ("parameter", 0.4, "chunk_type:methods"),
    "table": ("parameter", 0.3, "chunk_type:table"),
    "table_row_evidence": ("parameter", 0.5, "chunk_type:table_row_evidence"),
    "table_column_evidence": ("parameter", 0.5, "chunk_type:table_column_evidence"),
    "pdf_table_full_evidence": ("parameter", 0.5, "chunk_type:pdf_table_full_evidence"),
    "pdf_table_row_evidence": ("parameter", 0.6, "chunk_type:pdf_table_row_evidence"),
    "pdf_table_extreme_evidence": ("parameter", 0.45, "chunk_type:pdf_table_extreme_evidence"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Annotate chunks with symptom/cause/fix/parameter evidence layers.")
    parser.add_argument("--chunks", default="data/processed/literature_marker_chunks_repaired.jsonl")
    parser.add_argument("--out", default="data/processed/literature_marker_chunks_layered.jsonl")
    parser.add_argument("--report", default="data/eval/layering/layer_distribution.md")
    args = parser.parse_args()

    rows = [annotate_item(item) for item in read_jsonl(Path(args.chunks))]
    write_jsonl(Path(args.out), rows)
    write_report(Path(args.report), rows, Path(args.chunks), Path(args.out))
    counts = evidence_layer_counts(rows)
    print(f"Input chunks: {len(rows)}")
    for layer in [*LAYERS, "unlabeled"]:
        print(f"{layer}: {counts[layer]}")
    print(f"Wrote {args.out}")
    print(f"Report: {args.report}")


def annotate_item(item: dict) -> dict:
    annotated = dict(item)
    metadata = dict(item.get("metadata") or {})
    text = "\n".join(
        str(part or "")
        for part in (
            item.get("title"),
            metadata.get("section"),
            item.get("text"),
        )
    )
    scores, reasons = classify_layers(text, metadata)
    layers = [layer for layer in LAYERS if scores[layer] > 0]
    metadata["evidence_layers"] = layers
    metadata["evidence_layer_scores"] = scores
    metadata["evidence_layer_reasons"] = {layer: reasons[layer] for layer in LAYERS if reasons[layer]}
    annotated["metadata"] = metadata
    return annotated


def classify_layers(text: str, metadata: dict) -> tuple[dict[str, float], dict[str, list[str]]]:
    normalized = normalize_text(text)
    scores = {layer: 0.0 for layer in LAYERS}
    reasons = {layer: [] for layer in LAYERS}

    for layer, patterns in LAYER_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, normalized, flags=re.I):
                scores[layer] += 0.2
                reasons[layer].append(f"matched:{short_pattern(pattern)}")

    chunk_type = str(metadata.get("chunk_type") or "")
    hint = CHUNK_TYPE_LAYER_HINTS.get(chunk_type)
    if hint:
        layer, score, reason = hint
        scores[layer] += score
        reasons[layer].append(reason)

    for layer in LAYERS:
        scores[layer] = round(min(1.0, scores[layer]), 3)
    return scores, reasons


def evidence_layer_counts(rows: Iterable[dict]) -> collections.Counter:
    counts: collections.Counter = collections.Counter({layer: 0 for layer in LAYERS})
    counts["unlabeled"] = 0
    for row in rows:
        layers = list((row.get("metadata") or {}).get("evidence_layers") or [])
        if not layers:
            counts["unlabeled"] += 1
            continue
        for layer in layers:
            counts[layer] += 1
    return counts


def write_report(path: Path, rows: list[dict], source: Path, out: Path) -> None:
    counts = evidence_layer_counts(rows)
    chunk_types: collections.Counter = collections.Counter()
    layer_by_type: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for row in rows:
        metadata = row.get("metadata") or {}
        chunk_type = str(metadata.get("chunk_type") or "")
        chunk_types[chunk_type] += 1
        for layer in metadata.get("evidence_layers") or ["unlabeled"]:
            layer_by_type[chunk_type][layer] += 1

    lines = [
        "# Evidence Layer Distribution",
        "",
        f"- Source: `{source}`",
        f"- Output: `{out}`",
        f"- Chunks: {len(rows)}",
        "",
        "## Layers",
        "",
        "| Layer | Chunks |",
        "|---|---:|",
    ]
    for layer in [*LAYERS, "unlabeled"]:
        lines.append(f"| `{layer}` | {counts[layer]} |")

    lines.extend(["", "## Chunk Type Cross Tab", "", "| Chunk type | Total | Symptom | Cause | Fix | Parameter | Unlabeled |", "|---|---:|---:|---:|---:|---:|---:|"])
    for chunk_type, total in chunk_types.most_common():
        layer_counts = layer_by_type[chunk_type]
        lines.append(
            "| `{}` | {} | {} | {} | {} | {} | {} |".format(
                chunk_type or "(blank)",
                total,
                layer_counts["symptom"],
                layer_counts["cause"],
                layer_counts["fix"],
                layer_counts["parameter"],
                layer_counts["unlabeled"],
            )
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSONL at line {line_number}: {error}") from error
            if not isinstance(item, dict):
                raise ValueError(f"JSONL line {line_number} is not an object")
            yield item


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def normalize_text(text: str) -> str:
    text = str(text or "").lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def short_pattern(pattern: str) -> str:
    return pattern.replace("\\b", "").replace("\\s+", " ").strip()[:48]


if __name__ == "__main__":
    main()
