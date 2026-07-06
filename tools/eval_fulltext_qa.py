#!/usr/bin/env python3
"""Evaluate full-text literature retrieval against QA evidence quotes."""

from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path

from vector_store import (
    canonical_chunk_key,
    anchor_refs_for_candidate,
    cosine_similarity,
    create_embedder,
    figure_ref_matches,
    figure_refs_in_text,
    lexical_overlap,
    load_store_info,
    manual_query_intent,
    query_profile,
    second_stage_rerank_score,
    table_ref_matches,
    table_refs_in_text,
    tokenize,
)


DEFAULT_DB = "data/vector/fulltext_10pdf_bge_test.sqlite3"
DEFAULT_QA = "QA.txt"
DEFAULT_RESULTS = "data/eval/fulltext_qa_retrieval_results.jsonl"
DEFAULT_REPORT = "data/eval/fulltext_qa_retrieval_report.md"


@dataclass
class EvalResult:
    question: str
    expected_answer: str
    quote: str
    question_type: str
    top_chunk_ids: list[str]
    top_chunk_types: list[str]
    top_titles: list[str]
    top_scores: list[float]
    top_details: list[dict]
    quote_top1_hit: bool
    quote_top3_hit: bool
    quote_top5_hit: bool
    normalized_quote_top1_hit: bool
    normalized_quote_top3_hit: bool
    normalized_quote_top5_hit: bool
    token_top1_hit: bool
    token_top3_hit: bool
    token_top5_hit: bool
    gold_evidence_top1_hit: bool
    gold_evidence_top3_hit: bool
    gold_evidence_top5_hit: bool
    context_bound: bool
    answerability_top5_hit: bool
    answerability_reason: str
    evidence_sufficiency_top5_hit: bool
    evidence_sufficiency_reason: str
    best_quote_overlap: float
    best_normalized_quote_overlap: float
    route: dict


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate full-text RAG retrieval using QA quote evidence.")
    parser.add_argument("--qa", default=DEFAULT_QA, help="Input QA file. Supports JSON, JSONL, and loose QA.txt.")
    parser.add_argument("--db", default=DEFAULT_DB, help="SQLite vector database path.")
    parser.add_argument("--provider", default="local-bge-m3", choices=["hash", "openai-compatible", "local-bge-m3"])
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=30, help="First-stage candidates to rerank.")
    parser.add_argument("--out", default=DEFAULT_RESULTS, help="Detailed JSONL results.")
    parser.add_argument("--report", default=DEFAULT_REPORT, help="Markdown summary report.")
    parser.add_argument("--misses", type=int, default=12, help="Number of misses to show.")
    parser.add_argument("--vector-weight", type=float, default=0.7, help="Weight for vector similarity.")
    parser.add_argument("--keyword-weight", type=float, default=0.3, help="Weight for lexical overlap.")
    parser.add_argument(
        "--type-boosts",
        default="table:0.04,figure_context:0.04,methods:0.02,results:0.02,abstract:0.01,abbreviations:-0.04",
        help="Comma-separated chunk_type:boost pairs.",
    )
    parser.add_argument(
        "--token-threshold",
        type=float,
        default=0.55,
        help="Minimum quote-token containment score for token hit.",
    )
    parser.add_argument(
        "--scope-routing",
        choices=["on", "off"],
        default="on",
        help="Route questions before retrieval and apply scope constraints when useful.",
    )
    parser.add_argument(
        "--scope-doc-k",
        type=int,
        default=6,
        help="Maximum DOI candidates for medium-strength scope routing.",
    )
    args = parser.parse_args()

    qa_items = load_qa(Path(args.qa))
    rows, info = load_chunks(Path(args.db))
    embedder = create_embedder(args.provider, dimensions=int(info.get("dimensions") or 384))
    type_boosts = parse_type_boosts(args.type_boosts)

    results = [
        evaluate_one(
            item,
            rows,
            embedder,
            args.top_k,
            args.candidate_k,
            args.token_threshold,
            args.vector_weight,
            args.keyword_weight,
            type_boosts,
            args.scope_routing == "on",
            args.scope_doc_k,
        )
        for item in qa_items
    ]
    write_results(Path(args.out), results)
    write_report(Path(args.report), results, args)
    print_summary(results, args)


def evaluate_one(
    item: dict,
    rows: list[dict],
    embedder,
    top_k: int,
    candidate_k: int,
    token_threshold: float,
    vector_weight: float,
    keyword_weight: float,
    type_boosts: dict[str, float],
    scope_routing: bool,
    scope_doc_k: int,
) -> EvalResult:
    question = str(item.get("question", "")).strip()
    quote = str(item.get("quote", "")).strip()
    query_vector = embedder.embed([question])[0]
    query_tokens = set(tokenize(question))
    profile = query_profile(question)
    route = route_question(question) if scope_routing else open_route(question, "scope routing disabled")

    scored = []
    for row in rows:
        vector_score = cosine_similarity(query_vector, row["embedding"])
        keyword_score = lexical_overlap(query_tokens, row["text"])
        chunk_type = str(row["metadata"].get("chunk_type", ""))
        score = vector_weight * vector_score + keyword_weight * keyword_score + type_boosts.get(chunk_type, 0.0)
        scored.append((score, vector_score, keyword_score, row))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    scoped_scored, route = apply_scope_route(scored, route, top_k, candidate_k, scope_doc_k)
    candidates = scoped_scored[: candidate_window_size(top_k, candidate_k, profile)]
    reranked = []
    for score, vector_score, keyword_score, row in candidates:
        rerank_score, rerank_reasons = second_stage_rerank_score(
            question,
            row["text"],
            row["metadata"],
            score,
            vector_score,
            keyword_score,
        )
        rerank_score, scope_reasons = apply_scope_rerank_bonus(row, route, rerank_score)
        rerank_reasons = rerank_reasons + scope_reasons
        reranked.append((rerank_score, score, vector_score, keyword_score, rerank_reasons, row))
    reranked.sort(key=lambda pair: pair[0], reverse=True)
    top = select_diverse_top(reranked, top_k)

    quote_scores = [quote_match_score(quote, pair[5]["text"]) for pair in top]
    exact_hits = [quote_exact_hit(quote, pair[5]["text"]) for pair in top]
    normalized_quote_scores = [normalized_quote_match_score(quote, pair[5]["text"]) for pair in top]
    normalized_exact_hits = [
        normalized_quote_hit(quote, pair[5]["text"], normalized_quote_scores[index])
        for index, pair in enumerate(top)
    ]
    token_hits = [score >= token_threshold for score in quote_scores]

    top_details = [
        {
            "rank": rank,
            "chunk_id": pair[5]["chunk_id"],
            "canonical_chunk_id": canonical_chunk_key(pair[5]["chunk_id"], pair[5]["metadata"]),
            "title": pair[5]["title"],
            "doi": pair[5]["metadata"].get("doi", ""),
            "chunk_type": pair[5]["metadata"].get("chunk_type", ""),
            "section": pair[5]["metadata"].get("section", ""),
            "score": round(pair[0], 6),
            "base_score": round(pair[1], 6),
            "rerank_reasons": pair[4],
            "quote_overlap": round(quote_scores[rank - 1], 6),
            "normalized_quote_overlap": round(normalized_quote_scores[rank - 1], 6),
            "exact_quote_hit": exact_hits[rank - 1],
            "normalized_quote_hit": normalized_exact_hits[rank - 1],
            "token_hit": token_hits[rank - 1],
            "asset_count": len(pair[5]["metadata"].get("assets") or []),
            "text_preview": preview_text(pair[5]["text"], 520),
            "text_for_eval": pair[5]["text"],
        }
        for rank, pair in enumerate(top, start=1)
    ]
    gold_chunk_ids = [str(chunk_id) for chunk_id in item.get("gold_chunk_ids") or []]
    for detail in top_details:
        detail["gold_evidence_hit"] = gold_evidence_hit(gold_chunk_ids, detail)
    context_bound = route.get("constraint_strength") in {"medium", "hard"}
    answer_hit, answer_reason = answerability_hit(
        str(item.get("answer", "")).strip(),
        top_details,
        context_bound,
    )
    sufficiency_hit, sufficiency_reason = evidence_sufficiency_hit(
        str(item.get("answer", "")).strip(),
        top_details,
        context_bound,
    )

    def hit_at(flags: list[bool], limit: int) -> bool:
        return any(flags[: min(limit, len(flags))])

    return EvalResult(
        question=question,
        expected_answer=str(item.get("answer", "")).strip(),
        quote=quote,
        question_type=str(item.get("type", "")).strip() or "unknown",
        top_chunk_ids=[pair[5]["chunk_id"] for pair in top],
        top_chunk_types=[str(pair[5]["metadata"].get("chunk_type", "")) for pair in top],
        top_titles=[pair[5]["title"] for pair in top],
        top_scores=[round(pair[0], 6) for pair in top],
        top_details=top_details,
        quote_top1_hit=hit_at(exact_hits, 1),
        quote_top3_hit=hit_at(exact_hits, 3),
        quote_top5_hit=hit_at(exact_hits, 5),
        normalized_quote_top1_hit=hit_at(normalized_exact_hits, 1),
        normalized_quote_top3_hit=hit_at(normalized_exact_hits, 3),
        normalized_quote_top5_hit=hit_at(normalized_exact_hits, 5),
        token_top1_hit=hit_at(token_hits, 1),
        token_top3_hit=hit_at(token_hits, 3),
        token_top5_hit=hit_at(token_hits, 5),
        gold_evidence_top1_hit=gold_hit_at(top_details, 1),
        gold_evidence_top3_hit=gold_hit_at(top_details, 3),
        gold_evidence_top5_hit=gold_hit_at(top_details, 5),
        context_bound=context_bound,
        answerability_top5_hit=answer_hit,
        answerability_reason=answer_reason,
        evidence_sufficiency_top5_hit=sufficiency_hit,
        evidence_sufficiency_reason=sufficiency_reason,
        best_quote_overlap=round(max(quote_scores or [0.0]), 6),
        best_normalized_quote_overlap=round(max(normalized_quote_scores or [0.0]), 6),
        route=route,
    )


def load_chunks(db_path: Path) -> tuple[list[dict], dict[str, str]]:
    if not db_path.exists():
        raise FileNotFoundError(f"Vector database not found: {db_path}")
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        info = load_store_info(conn)
        rows = []
        for row in conn.execute("SELECT * FROM chunks"):
            metadata = json.loads(row["metadata_json"] or "{}")
            metadata.setdefault("title", str(row["title"] or ""))
            metadata.setdefault("chunk_id", str(row["chunk_id"] or ""))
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


def select_diverse_top(scored: list[tuple], top_k: int) -> list[tuple]:
    selected = []
    seen = set()
    deferred = []
    for item in scored:
        row = item[5]
        key = canonical_chunk_key(row["chunk_id"], row["metadata"])
        if key in seen:
            deferred.append(item)
            continue
        selected.append(item)
        seen.add(key)
        if len(selected) >= top_k:
            return selected
    for item in deferred:
        selected.append(item)
        if len(selected) >= top_k:
            break
    return selected


def parse_type_boosts(value: str) -> dict[str, float]:
    if value.strip().lower() in {"", "none", "off"}:
        return {}
    boosts: dict[str, float] = {}
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"Invalid type boost item: {item}")
        key, raw_score = item.split(":", 1)
        boosts[key.strip()] = float(raw_score.strip())
    return boosts


def candidate_window_size(top_k: int, candidate_k: int, profile: dict) -> int:
    base = max(top_k, candidate_k)
    if manual_query_intent(profile):
        return max(base, 180)
    return base


def open_route(question: str, reason: str) -> dict:
    return {
        "route": "open_global",
        "constraint_strength": "none",
        "target_doi": "",
        "target_title": "",
        "target_figure": "",
        "target_table": "",
        "evidence_types": [],
        "candidate_dois": [],
        "question_terms": sorted(route_terms(question)),
        "scope_size": 0,
        "original_size": 0,
        "reasons": [reason],
    }


def route_question(question: str) -> dict:
    text = normalize_quote_text(question)
    raw = str(question or "")
    profile = query_profile(question)
    question_terms = sorted(route_terms(question))
    doi_match = re.search(r"\b10\.\d{4,9}/[-._;()/:a-z0-9]+\b", text, flags=re.I)
    reasons: list[str] = []

    figure_refs = sorted(profile.get("figure_refs") or [])
    table_refs = sorted(profile.get("table_refs") or [])
    target_figure = figure_refs[0] if figure_refs else ""
    target_table = table_refs[0] if table_refs else ""

    context_words = bool(
        re.search(
            r"\b(this|the)\s+(study|paper|article|caption|figure|table)\b|"
            r"\baccording\s+to\b|\bbased\s+on\b|\bin\s+the\s+(study|caption|figure|table)\b|"
            r"本研究|该研究|该论文|文中|图注|图释|表注|根据图|根据表|结合正文|泳道|车道|"
            r"\blane\s*\d*|\bpanel\b|\bbuffer\s*#?\s*\d+",
            text,
            flags=re.I,
        )
    )
    figure_or_table = bool(profile.get("figure_question") or profile.get("table_question"))
    method_like = bool(profile.get("method_question"))

    if doi_match:
        reasons.append("explicit_doi")
        return {
            "route": "hard_document",
            "constraint_strength": "hard",
            "target_doi": doi_match.group(0),
            "target_title": "",
            "target_figure": target_figure,
            "target_table": target_table,
            "evidence_types": preferred_evidence_types(profile),
            "candidate_dois": [doi_match.group(0)],
            "question_terms": question_terms,
            "scope_size": 0,
            "original_size": 0,
            "reasons": reasons,
        }

    if figure_or_table and (context_words or target_figure or target_table):
        reasons.append("context_bound_figure_or_table")
        return {
            "route": "medium_anchor_first",
            "constraint_strength": "medium",
            "target_doi": "",
            "target_title": "",
            "target_figure": target_figure,
            "target_table": target_table,
            "evidence_types": preferred_evidence_types(profile),
            "candidate_dois": [],
            "question_terms": question_terms,
            "scope_size": 0,
            "original_size": 0,
            "reasons": reasons,
        }

    if context_words:
        reasons.append("context_bound_text")
        return {
            "route": "medium_anchor_first",
            "constraint_strength": "medium",
            "target_doi": "",
            "target_title": "",
            "target_figure": target_figure,
            "target_table": target_table,
            "evidence_types": preferred_evidence_types(profile),
            "candidate_dois": [],
            "question_terms": question_terms,
            "scope_size": 0,
            "original_size": 0,
            "reasons": reasons,
        }

    if method_like:
        reasons.append("method_or_condition_question")
        return {
            "route": "soft_domain_boost",
            "constraint_strength": "soft",
            "target_doi": "",
            "target_title": "",
            "target_figure": target_figure,
            "target_table": target_table,
            "evidence_types": preferred_evidence_types(profile),
            "candidate_dois": [],
            "question_terms": question_terms,
            "scope_size": 0,
            "original_size": 0,
            "reasons": reasons,
        }

    return open_route(raw, "generic_open_question")


def preferred_evidence_types(profile: dict) -> list[str]:
    if profile.get("buffer_recipe_question"):
        return [
            "table",
            "table_row_evidence",
            "pdf_table_full_evidence",
            "pdf_table_row_evidence",
            "figure_context",
            "figure_evidence",
            "figure_bundle_evidence",
            "results",
            "methods",
            "method_evidence",
        ]
    if profile.get("table_question"):
        return [
            "table",
            "table_row_evidence",
            "table_column_evidence",
            "pdf_table_full_evidence",
            "pdf_table_row_evidence",
            "pdf_table_extreme_evidence",
        ]
    if profile.get("figure_question"):
        return ["figure_context", "figure_evidence", "figure_bundle_evidence", "results", "methods", "method_evidence"]
    if profile.get("method_question"):
        return ["methods", "method_evidence", "body", "results", "figure_context", "table"]
    return []


def apply_scope_route(
    scored: list[tuple],
    route: dict,
    top_k: int,
    candidate_k: int,
    scope_doc_k: int,
) -> tuple[list[tuple], dict]:
    route = dict(route)
    route["original_size"] = len(scored)
    strength = route.get("constraint_strength")

    if strength == "hard" and route.get("target_doi"):
        target = normalize_doi(route["target_doi"])
        scoped = [item for item in scored if normalize_doi(item[3]["metadata"].get("doi", "")) == target]
        route["candidate_dois"] = [route["target_doi"]]
        route["scope_size"] = len(scoped)
        if scoped:
            return scoped, route
        route["reasons"] = list(route.get("reasons") or []) + ["hard_scope_empty_fallback"]
        route["constraint_strength"] = "soft"
        return apply_scope_route(scored, route, top_k, candidate_k, scope_doc_k)

    if strength == "medium":
        candidate_dois = select_candidate_dois(scored, route, max(1, scope_doc_k))
        route["candidate_dois"] = candidate_dois
        route["scope_size"] = len(scored)
        route["reasons"] = list(route.get("reasons") or []) + ["medium_soft_scope_no_filter"]
        return scored, route

    route["scope_size"] = len(scored)
    return scored, route


def select_candidate_dois(scored: list[tuple], route: dict, doc_k: int) -> list[str]:
    doc_scores: dict[str, float] = {}
    doc_hits: dict[str, int] = {}
    for rank, (score, vector_score, keyword_score, row) in enumerate(scored[: min(len(scored), 1200)], start=1):
        metadata = row["metadata"]
        doi = str(metadata.get("doi") or "").strip()
        if not doi:
            continue
        anchor_score = score + doc_anchor_bonus(row, route)
        # Earlier vector ranks should matter, but not enough to overwhelm entity matches.
        anchor_score += max(0.0, 0.035 * (1.0 - rank / 1200))
        if doi not in doc_scores:
            doc_scores[doi] = anchor_score
            doc_hits[doi] = 1
        else:
            doc_scores[doi] = max(doc_scores[doi], anchor_score) + min(0.02, 0.002 * doc_hits[doi])
            doc_hits[doi] += 1
    return [doi for doi, _ in sorted(doc_scores.items(), key=lambda item: item[1], reverse=True)[:doc_k]]


def doc_anchor_bonus(row: dict, route: dict) -> float:
    metadata = row["metadata"]
    text = normalize_quote_text(" ".join([row.get("title", ""), str(metadata.get("section") or ""), row.get("text", "")[:1400]]))
    question_terms = route_key_terms(route)
    text_tokens = set(tokenize(text))
    shared_terms = question_terms.intersection(text_tokens)
    bonus = min(0.14, 0.018 * len(shared_terms))
    chunk_type = str(metadata.get("chunk_type", ""))

    figure_ref = str(route.get("target_figure") or "")
    if figure_ref:
        candidate_refs = anchor_refs_for_candidate("figure", text, metadata)
        if any(figure_ref_matches(ref, {figure_ref}) for ref in candidate_refs):
            bonus += 0.18
        if chunk_type in {"figure_context", "figure_evidence", "figure_bundle_evidence"}:
            bonus += 0.04

    table_ref = str(route.get("target_table") or "")
    if table_ref:
        candidate_refs = anchor_refs_for_candidate("table", text, metadata)
        if any(table_ref_matches(ref, {table_ref}) for ref in candidate_refs):
            bonus += 0.16
        if chunk_type in {
            "table",
            "table_row_evidence",
            "table_column_evidence",
            "pdf_table_full_evidence",
            "pdf_table_row_evidence",
            "pdf_table_extreme_evidence",
        }:
            bonus += 0.04

    if chunk_type in set(route.get("evidence_types") or []):
        bonus += 0.025
    return bonus


def route_key_terms(route: dict) -> set[str]:
    return set(route.get("question_terms") or [])


def route_terms(question: str) -> set[str]:
    profile = query_profile(question)
    generic = {
        "according",
        "based",
        "figure",
        "table",
        "study",
        "research",
        "specific",
        "respectively",
        "what",
        "which",
        "using",
        "used",
        "conditions",
        "method",
        "methods",
        "buffer",
        "gel",
        "electrophoresis",
        "根据",
        "图注",
        "图释",
        "本研究",
        "该研究",
        "分别",
        "什么",
        "多少",
    }
    terms = {
        token
        for token in set(tokenize(question)).union(profile.get("key_terms") or set())
        if len(token) >= 3 and token not in generic
    }
    normalized = normalize_quote_text(question)
    for match in re.finditer(r"\b(?:buffer|lane)\s*#?\s*\d+[a-z]?\b", normalized, flags=re.I):
        terms.add(match.group(0).replace(" ", ""))
    for match in re.finditer(r"\b(?:igg|bsa|lyz|lds|sds|eof|odap|bpb)\b[-\w]*", normalized, flags=re.I):
        terms.add(match.group(0).lower())
    return terms


def apply_scope_rerank_bonus(row: dict, route: dict, score: float) -> tuple[float, list[str]]:
    reasons: list[str] = []
    strength = route.get("constraint_strength")
    chunk_type = str(row["metadata"].get("chunk_type", ""))

    if strength == "hard" and row["metadata"].get("doi") in set(route.get("candidate_dois") or []):
        score += 0.03
        reasons.append("scope_doi_candidate")
    elif strength == "medium" and row["metadata"].get("doi") in set(route.get("candidate_dois") or []):
        score += 0.012
        reasons.append("scope_doi_candidate_soft")

    if chunk_type in set(route.get("evidence_types") or []):
        score += 0.015
        reasons.append("scope_preferred_type")

    target_figure = str(route.get("target_figure") or "")
    if target_figure:
        candidate_refs = anchor_refs_for_candidate("figure", normalize_quote_text(row["text"]), row["metadata"])
        if any(figure_ref_matches(ref, {target_figure}) for ref in candidate_refs):
            score += 0.12
            reasons.append("scope_figure_ref")
        elif candidate_refs:
            score -= 0.05
            reasons.append("scope_figure_ref_mismatch")

    target_table = str(route.get("target_table") or "")
    if target_table:
        candidate_refs = anchor_refs_for_candidate("table", normalize_quote_text(row["text"]), row["metadata"])
        if any(table_ref_matches(ref, {target_table}) for ref in candidate_refs):
            score += 0.12
            reasons.append("scope_table_ref")
        elif candidate_refs:
            score -= 0.05
            reasons.append("scope_table_ref_mismatch")

    if strength == "soft" and chunk_type in set(route.get("evidence_types") or []):
        score += 0.01
        reasons.append("soft_scope_type")

    return score, reasons


def normalize_doi(value: str) -> str:
    return str(value or "").strip().lower().rstrip(".,;")


def load_qa(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8-sig")
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return validate_qa_items(parsed)
        if isinstance(parsed, dict):
            return validate_qa_items([parsed])
    except json.JSONDecodeError:
        pass

    jsonl_items = try_load_jsonl(text)
    if jsonl_items:
        return validate_qa_items(jsonl_items)

    return validate_qa_items(parse_loose_qa_text(text))


def try_load_jsonl(text: str) -> list[dict]:
    items = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            return []
        if not isinstance(value, dict):
            return []
        items.append(value)
    return items


def parse_loose_qa_text(text: str) -> list[dict]:
    starts = [match.start() for match in re.finditer(r'"question"\s*:', text)]
    items = []
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else len(text)
        block = text[start:end]
        item = {
            "question": extract_field(block, "question"),
            "answer": extract_field(block, "answer"),
            "quote": extract_field(block, "quote"),
            "type": extract_field(block, "type"),
        }
        if item["question"]:
            items.append(item)
    return items


def extract_field(block: str, field: str) -> str:
    match = re.search(rf'"{re.escape(field)}"\s*:\s*"', block)
    if not match:
        return ""
    start = match.end()
    next_field = re.search(r'"\s*,\s*"(question|answer|quote|type)"\s*:', block[start:], flags=re.S)
    next_object = re.search(r'"\s*[,}]', block[start:], flags=re.S)
    candidates = [m.start() for m in [next_field, next_object] if m]
    end = start + min(candidates) if candidates else len(block)
    value = block[start:end]
    value = re.sub(r'"\s*,?\s*$', "", value.strip(), flags=re.S)
    return unescape_loose_string(value)


def unescape_loose_string(value: str) -> str:
    value = value.replace("\\n", "\n").replace('\\"', '"').replace("\\/", "/")
    value = re.sub(r"\s+", " ", value)
    return value.strip(" \t\r\n,")


def validate_qa_items(items: list[dict]) -> list[dict]:
    cleaned = []
    for item in items:
        question = str(item.get("question", "")).strip()
        if not question:
            continue
        cleaned_item = {
            "question": question,
            "answer": str(item.get("answer", "")).strip(),
            "quote": str(item.get("quote", "")).strip(),
            "type": str(item.get("type", "")).strip(),
        }
        for field in (
            "id",
            "doi",
            "title",
            "gold_chunk_ids",
            "source_chunk_type",
            "difficulty",
            "requires_table",
            "requires_figure",
            "answerable",
        ):
            if field in item:
                cleaned_item[field] = item[field]
        cleaned.append(cleaned_item)
    if not cleaned:
        raise ValueError("No QA items found")
    return cleaned


def quote_exact_hit(quote: str, text: str) -> bool:
    quote_norm = normalize_for_substring(quote)
    text_norm = normalize_for_substring(text)
    if not quote_norm:
        return False
    if quote_norm in text_norm:
        return True
    key = longest_meaningful_span(quote_norm)
    return bool(key and key in text_norm)


def quote_match_score(quote: str, text: str) -> float:
    quote_tokens = evidence_tokens(quote)
    text_tokens = evidence_tokens(text)
    if not quote_tokens or not text_tokens:
        return 0.0
    intersection = quote_tokens & text_tokens
    containment = len(intersection) / len(quote_tokens)
    f_score = len(intersection) / math.sqrt(len(quote_tokens) * len(text_tokens))
    return max(containment, f_score)


def normalized_quote_exact_hit(quote: str, text: str) -> bool:
    quote_norm = normalize_quote_for_substring(quote)
    text_norm = normalize_quote_for_substring(text)
    if not quote_norm:
        return False
    if quote_norm in text_norm:
        return True
    key = longest_meaningful_span(quote_norm)
    return bool(key and key in text_norm)


def normalized_quote_match_score(quote: str, text: str) -> float:
    quote_tokens = normalized_evidence_tokens(quote)
    text_tokens = normalized_evidence_tokens(text)
    if not quote_tokens or not text_tokens:
        return 0.0
    intersection = quote_tokens & text_tokens
    containment = len(intersection) / len(quote_tokens)
    f_score = len(intersection) / math.sqrt(len(quote_tokens) * len(text_tokens))
    number_score = normalized_number_score(quote, text)
    return max(containment, f_score, number_score)


def normalized_quote_hit(quote: str, text: str, score: float) -> bool:
    if normalized_quote_exact_hit(quote, text):
        return True
    quote_numbers = set(re.findall(r"\d+(?:\.\d+)?", normalize_quote_text(quote)))
    number_score = normalized_number_score(quote, text)
    if quote_numbers and number_score < 0.8:
        return False
    threshold = 0.88 if quote_numbers else 0.93
    return score >= threshold


def evidence_lineage_keys(chunk_id: str) -> set[str]:
    """Return equivalent parent/derived keys for table, figure, and method chunks."""
    current = str(chunk_id or "").strip()
    if not current:
        return set()

    keys = {current}
    structural_suffix = re.compile(r":(?:table-row|table-column|figure|method):[^:]+$")
    while True:
        parent = structural_suffix.sub("", current)
        if parent == current:
            break
        keys.add(parent)
        current = parent
    return keys


def gold_evidence_hit(gold_chunk_ids: list[str], top_detail: dict) -> bool:
    if not gold_chunk_ids:
        return False

    top_keys: set[str] = set()
    top_keys.update(evidence_lineage_keys(str(top_detail.get("chunk_id", ""))))
    top_keys.update(evidence_lineage_keys(str(top_detail.get("canonical_chunk_id", ""))))
    if not top_keys:
        return False

    gold_keys: set[str] = set()
    for gold_id in gold_chunk_ids:
        gold_keys.update(evidence_lineage_keys(str(gold_id)))
    return bool(gold_keys & top_keys)


def gold_hit_at(top_details: list[dict], limit: int) -> bool:
    return any(bool(detail.get("gold_evidence_hit")) for detail in top_details[: min(limit, len(top_details))])


def answerability_hit(expected_answer: str, top_details: list[dict], context_bound: bool) -> tuple[bool, str]:
    expected_tokens = normalized_evidence_tokens(expected_answer)
    if not expected_tokens:
        return False, "empty_expected_answer"

    combined_text = " ".join(
        str(detail.get("text_for_eval") or detail.get("text_preview", ""))
        for detail in top_details
    )
    combined_tokens = normalized_evidence_tokens(combined_text)
    if not combined_tokens:
        return False, "empty_retrieved_text"

    number_score = answerability_number_score(expected_answer, combined_text)
    number_ok = number_score >= 0.75 or not re.search(r"\d", expected_answer)
    if number_ok:
        for field, reason in (
            ("exact_quote_hit", "exact_quote_hit"),
            ("normalized_quote_hit", "normalized_quote_hit"),
            ("gold_evidence_hit", "gold_evidence_hit"),
        ):
            if any(bool(detail.get(field)) for detail in top_details):
                return True, reason

    coverage = len(expected_tokens & combined_tokens) / len(expected_tokens)
    expected_salient_tokens = answerability_tokens(expected_answer)
    combined_salient_tokens = answerability_tokens(combined_text)
    if len(expected_salient_tokens) >= 2:
        salient_coverage = len(expected_salient_tokens & combined_salient_tokens) / len(expected_salient_tokens)
        coverage = max(coverage, salient_coverage)
    threshold = 0.55 if context_bound else 0.50
    if coverage >= threshold and number_ok:
        return True, "expected_answer_token_coverage"
    return False, "insufficient_expected_answer_coverage"


def evidence_sufficiency_hit(expected_answer: str, top_details: list[dict], context_bound: bool) -> tuple[bool, str]:
    combined_text = " ".join(
        str(detail.get("text_for_eval") or detail.get("text_preview", ""))
        for detail in top_details
    )
    numbers_ok, number_reason = answerability_number_status(expected_answer, combined_text)
    has_number_gap = bool(re.search(r"\d", expected_answer) and not numbers_ok)
    if has_number_gap and number_reason == "number_conflict":
        return False, number_reason

    if any(bool(detail.get("exact_quote_hit")) for detail in top_details):
        return True, "exact_quote_hit"
    if any(bool(detail.get("normalized_quote_hit")) for detail in top_details):
        return True, "normalized_quote_hit"
    if any(bool(detail.get("gold_evidence_hit")) for detail in top_details):
        return True, "gold_evidence_hit"
    if not has_number_gap and any(bool(detail.get("token_hit")) for detail in top_details):
        return True, "token_hit"

    overlap_threshold = 0.88 if context_bound else 0.82
    if any(float(detail.get("normalized_quote_overlap") or 0.0) >= overlap_threshold for detail in top_details):
        return True, "high_normalized_quote_overlap"

    strict_hit, strict_reason = answerability_hit(expected_answer, top_details, context_bound)
    if strict_hit:
        return True, strict_reason
    if has_number_gap:
        return False, number_reason
    return False, "insufficient_evidence"


def answerability_tokens(text: str) -> set[str]:
    tokens = normalized_evidence_tokens(text)
    salient = {normalize_number_word(token) for token in tokens if re.search(r"[a-z0-9]", token)}
    return {token for token in salient if token and token not in STOPWORDS}


def answerability_number_score(expected_answer: str, text: str) -> float:
    expected_numbers = answerability_numbers(expected_answer)
    if not expected_numbers:
        return 0.0
    text_numbers = answerability_numbers(text)
    return len(expected_numbers & text_numbers) / len(expected_numbers)


def answerability_number_status(expected_answer: str, text: str) -> tuple[bool, str]:
    expected_numbers = answerability_numbers(expected_answer)
    if not expected_numbers:
        return True, "no_expected_numbers"
    text_numbers = answerability_numbers(text)
    missing = expected_numbers - text_numbers
    if not missing:
        return True, "numbers_match"
    if not text_numbers:
        return False, "number_missing"
    if expected_numbers & text_numbers:
        return False, "number_missing"
    return False, "number_conflict"


def answerability_numbers(text: str) -> set[str]:
    normalized = normalize_quote_text(text)
    numbers = set(re.findall(r"\d+(?:\.\d+)?", normalized))
    numbers.update(
        normalize_number_word(match.group(0))
        for match in re.finditer(
            r"\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|"
            r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)\b",
            normalized,
        )
    )
    return {number for number in numbers if number}


def normalize_number_word(token: str) -> str:
    return {
        "zero": "0",
        "one": "1",
        "two": "2",
        "three": "3",
        "four": "4",
        "five": "5",
        "six": "6",
        "seven": "7",
        "eight": "8",
        "nine": "9",
        "ten": "10",
        "twenty": "20",
        "thirty": "30",
        "forty": "40",
        "fifty": "50",
        "sixty": "60",
        "seventy": "70",
        "eighty": "80",
        "ninety": "90",
    }.get(token, token)


def evidence_tokens(text: str) -> set[str]:
    normalized = normalize_text(text)
    tokens = set(re.findall(r"[a-z0-9α-ωµμ]+(?:[-][a-z0-9α-ωµμ]+)?", normalized))
    cjk = re.findall(r"[\u4e00-\u9fff]", text)
    tokens.update("".join(cjk[i : i + 2]) for i in range(max(0, len(cjk) - 1)))
    return {token for token in tokens if len(token) >= 2 and token not in STOPWORDS}


def normalized_evidence_tokens(text: str) -> set[str]:
    normalized = normalize_quote_text(text)
    tokens = set(re.findall(r"[a-z0-9]+(?:[-'][a-z0-9]+)?", normalized))
    cjk = re.findall(r"[\u4e00-\u9fff]", str(text or ""))
    tokens.update("".join(cjk[i : i + 2]) for i in range(max(0, len(cjk) - 1)))
    tokens.update(bilingual_alias_tokens(str(text or ""), normalized))
    return {token for token in tokens if len(token) >= 2 and token not in STOPWORDS}


def bilingual_alias_tokens(raw_text: str, normalized_text: str) -> set[str]:
    raw = str(raw_text or "").lower()
    normalized = str(normalized_text or "").lower()
    aliases: set[str] = set()
    for canonical_tokens, patterns in BILINGUAL_ALIAS_GROUPS:
        if any(re.search(pattern, raw, flags=re.I) or re.search(pattern, normalized, flags=re.I) for pattern in patterns):
            aliases.update(canonical_tokens)
    return aliases


BILINGUAL_ALIAS_GROUPS = [
    ({"cystin", "cystine"}, [r"\bcystin(?:e)?\b", r"胱氨酸"]),
    ({"acetone"}, [r"\bacetone\b", r"丙酮"]),
    ({"thiourea"}, [r"\bthiourea\b", r"硫脲"]),
    ({"electroosmotic", "flow", "eof"}, [r"\beof\b", r"\belectroosmotic\s+flow\b", r"电渗流", r"電滲流"]),
    ({"bromophenol", "blue", "bpb"}, [r"\bbpb\b", r"\bbromophenol\s+blue\b", r"溴酚蓝", r"溴酚藍"]),
    ({"cathode"}, [r"\bcathode\b", r"阴极", r"陰極"]),
    ({"anode"}, [r"\banode\b", r"阳极", r"陽極"]),
    ({"amino", "group"}, [r"\bamino\s+group\b", r"氨基"]),
    ({"carboxy", "group"}, [r"\bcarboxy\s+group\b", r"羧基"]),
    ({"mobility", "migration"}, [r"\bmobility\b", r"\bmigration\b", r"迁移率", r"遷移率"]),
    ({"peak"}, [r"\bpeak\b", r"峰"]),
    ({"unassigned"}, [r"\bunassigned\b", r"未分配", r"未指认", r"未指認"]),
    ({"before"}, [r"\bbefore\b", r"之前", r"前"]),
    ({"corresponds", "correspond"}, [r"\bcorresponds?\b", r"对应", r"對應"]),
    ({"paralysis"}, [r"\bparalysis\b", r"瘫痪", r"癱瘓"]),
    ({"lower", "limbs"}, [r"\blower\s+limbs?\b", r"下肢"]),
    ({"plastic", "backing"}, [r"\bplastic\s+backing\b", r"塑料背衬", r"塑膠背襯"]),
]


STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "from",
    "were",
    "was",
    "are",
    "into",
    "using",
    "used",
    "study",
}


def normalize_for_substring(text: str) -> str:
    text = normalize_text(text)
    return re.sub(r"[^a-z0-9α-ωµμ\u4e00-\u9fff]+", "", text)


def normalize_quote_for_substring(text: str) -> str:
    text = normalize_quote_text(text)
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", text)


def normalize_quote_text(text: str) -> str:
    text = str(text or "").lower()
    text = html_to_inline_text(text)
    text = normalize_unicode_symbols(text)
    text = normalize_math_words(text)
    text = normalize_scientific_notation(text)
    text = re.sub(r"!\[[^\]]*\]\([^)]+\)", " ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"[*_`#>$]+", " ", text)
    text = text.replace("|", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def html_to_inline_text(text: str) -> str:
    text = re.sub(r"<\s*br\s*/?\s*>", " ", text, flags=re.I)
    text = re.sub(r"<\s*sup\s*>(.*?)<\s*/\s*sup\s*>", r"^\1", text, flags=re.I | re.S)
    text = re.sub(r"<\s*sub\s*>(.*?)<\s*/\s*sub\s*>", r"_\1", text, flags=re.I | re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    return text


def normalize_unicode_symbols(text: str) -> str:
    replacements = {
        "μ": "micro",
        "µ": "micro",
        "渭": "micro",
        "碌": "micro",
        "𝜇": "micro",
        "π": "pi",
        "𝜋": "pi",
        "ϕ": "phi",
        "φ": "phi",
        "α": "alpha",
        "β": "beta",
        "γ": "gamma",
        "δ": "delta",
        "×": "x",
        "脳": "x",
        "−": "-",
        "–": "-",
        "—": "-",
        "鈭?": "-",
        "±": "+-",
        "卤": "+-",
        "′": "'",
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
        "℃": " c ",
        "°c": " c ",
        "潞c": " c ",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def normalize_math_words(text: str) -> str:
    math_map = {
        "𝐚": "a",
        "𝐜": "c",
        "𝐩": "p",
        "𝐬": "s",
        "𝐳": "z",
        "𝑧": "z",
        "𝑝": "p",
        "𝑎": "a",
        "𝑅": "r",
    }
    for old, new in math_map.items():
        text = text.replace(old, new)
    return text


def normalize_scientific_notation(text: str) -> str:
    text = re.sub(r"(\d+(?:\.\d+)?)\s*[x×]\s*10\s*[-^]?\s*(\d+)", r"\1 x 10-\2", text)
    text = re.sub(r"10\s*(?:\^)?\s*[-−]\s*(\d+)", r"10-\1", text)
    return text


def normalized_number_score(quote: str, text: str) -> float:
    quote_numbers = set(re.findall(r"\d+(?:\.\d+)?", normalize_quote_text(quote)))
    if not quote_numbers:
        return 0.0
    text_numbers = set(re.findall(r"\d+(?:\.\d+)?", normalize_quote_text(text)))
    return len(quote_numbers & text_numbers) / len(quote_numbers)


def normalize_text(text: str) -> str:
    text = str(text or "").lower()
    text = text.replace("‐", "-").replace("‑", "-").replace("–", "-").replace("—", "-")
    text = text.replace("µ", "μ")
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def preview_text(text: str, limit: int) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)].rstrip() + "..."


def longest_meaningful_span(text: str) -> str:
    spans = re.split(r"[\.;。；|]", text)
    spans = [span.strip() for span in spans if len(span.strip()) >= 35]
    return max(spans, key=len) if spans else ""


def write_results(path: Path, results: list[EvalResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result.__dict__, ensure_ascii=False) + "\n")


def write_report(path: Path, results: list[EvalResult], args: argparse.Namespace) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    total = len(results)
    by_type = sorted({result.question_type for result in results})
    lines = [
        "# Full-text QA Retrieval Evaluation",
        "",
        f"- Vector DB: `{args.db}`",
        f"- QA file: `{args.qa}`",
        f"- Results: `{args.out}`",
        f"- Questions: {total}",
        f"- Top-k: {args.top_k}",
        f"- Candidate-k: {args.candidate_k}",
        f"- Scope routing: `{args.scope_routing}`",
        f"- Scope doc-k: {args.scope_doc_k}",
        f"- Score: `{args.vector_weight} * vector + {args.keyword_weight} * keyword + type_boost`",
        "- Rerank: `query-aware second stage for figure/table/number/method evidence`",
        f"- Type boosts: `{args.type_boosts}`",
        "",
        "## Summary",
        "",
        "| Metric | Result |",
        "|---|---:|",
    ]
    for label, attr in [
        ("Quote Top1", "quote_top1_hit"),
        ("Quote Top3", "quote_top3_hit"),
        ("Quote Top5", "quote_top5_hit"),
        ("Normalized Quote Top1", "normalized_quote_top1_hit"),
        ("Normalized Quote Top3", "normalized_quote_top3_hit"),
        ("Normalized Quote Top5", "normalized_quote_top5_hit"),
        ("Token Top1", "token_top1_hit"),
        ("Token Top3", "token_top3_hit"),
        ("Token Top5", "token_top5_hit"),
        ("Gold Evidence Top1", "gold_evidence_top1_hit"),
        ("Gold Evidence Top3", "gold_evidence_top3_hit"),
        ("Gold Evidence Top5", "gold_evidence_top5_hit"),
        ("Answerability Top5", "answerability_top5_hit"),
        ("Evidence Sufficiency Top5", "evidence_sufficiency_top5_hit"),
    ]:
        count = sum(bool(getattr(result, attr)) for result in results)
        lines.append(f"| {label} | {count}/{total} = {count / total:.1%} |")

    lines.extend(["", "## By Type", "", "| Type | Questions | Token Top3 | Token Top5 |", "|---|---:|---:|---:|"])
    for question_type in by_type:
        subset = [result for result in results if result.question_type == question_type]
        top3 = sum(result.token_top3_hit for result in subset)
        top5 = sum(result.token_top5_hit for result in subset)
        lines.append(
            f"| {question_type} | {len(subset)} | {top3}/{len(subset)} = {top3 / len(subset):.1%} | "
            f"{top5}/{len(subset)} = {top5 / len(subset):.1%} |"
        )

    route_counts: dict[str, int] = {}
    for result in results:
        label = f"{result.route.get('route')}:{result.route.get('constraint_strength')}"
        route_counts[label] = route_counts.get(label, 0) + 1
    lines.extend(["", "## By Route", "", "| Route | Questions |", "|---|---:|"])
    for label, count in sorted(route_counts.items()):
        lines.append(f"| `{label}` | {count} |")

    misses = [result for result in results if not result.token_top3_hit]
    if misses:
        lines.extend(["", "## Top3 Miss Diagnostics", ""])
        for index, result in enumerate(misses[: args.misses], start=1):
            lines.append(f"### Miss {index}")
            lines.append("")
            lines.append(f"- Type: `{result.question_type}`")
            lines.append(
                f"- Route: `{result.route.get('route')}` / `{result.route.get('constraint_strength')}`"
            )
            if result.route.get("candidate_dois"):
                lines.append(f"- Candidate DOIs: `{', '.join(result.route.get('candidate_dois') or [])}`")
            lines.append(f"- Scope size: `{result.route.get('scope_size')}` / `{result.route.get('original_size')}`")
            lines.append(f"- Best quote overlap in Top{args.top_k}: `{result.best_quote_overlap:.3f}`")
            lines.append(
                f"- Best normalized quote overlap in Top{args.top_k}: `{result.best_normalized_quote_overlap:.3f}`"
            )
            lines.append(f"- Token Top5 hit: `{result.token_top5_hit}`")
            lines.append(f"- Context bound: `{result.context_bound}`")
            lines.append(
                f"- Answerability Top5 hit: `{result.answerability_top5_hit}` ({result.answerability_reason})"
            )
            lines.append(
                f"- Evidence Sufficiency Top5 hit: `{result.evidence_sufficiency_top5_hit}` "
                f"({result.evidence_sufficiency_reason})"
            )
            lines.append("")
            lines.append("**Question**")
            lines.append("")
            lines.append(f"> {result.question}")
            lines.append("")
            if result.expected_answer:
                lines.append("**Expected Answer**")
                lines.append("")
                lines.append(f"> {result.expected_answer}")
                lines.append("")
            if result.quote:
                lines.append("**Evidence Quote**")
                lines.append("")
                lines.append(f"> {preview_text(result.quote, 900)}")
                lines.append("")
            lines.append("**Top Retrieved Chunks**")
            lines.append("")
            lines.append(
                "| Rank | Chunk | Type | DOI | Score | Quote Overlap | Normalized Overlap | Assets | Exact Quote | Normalized Quote |"
            )
            lines.append("|---:|---|---|---|---:|---:|---:|---:|---|---|")
            for detail in result.top_details:
                lines.append(
                    "| {rank} | `{chunk_id}` | `{chunk_type}` | `{doi}` | {score:.4f} | {quote_overlap:.3f} | {normalized_quote_overlap:.3f} | {asset_count} | {exact_quote_hit} | {normalized_quote_hit} |".format(
                        **detail
                    )
                )
            lines.append("")
            for detail in result.top_details:
                lines.append(f"**Top {detail['rank']} Preview**")
                lines.append("")
                lines.append(f"- Chunk: `{detail['chunk_id']}`")
                if detail.get("section"):
                    lines.append(f"- Section: `{detail['section']}`")
                lines.append("")
                lines.append(f"> {detail['text_preview']}")
                lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def print_summary(results: list[EvalResult], args: argparse.Namespace) -> None:
    total = len(results)
    print(f"Questions: {total}")
    print(f"DB: {args.db}")
    print(f"Results: {args.out}")
    print(f"Report: {args.report}")
    for label, attr in [
        ("quote_top1", "quote_top1_hit"),
        ("quote_top3", "quote_top3_hit"),
        ("quote_top5", "quote_top5_hit"),
        ("normalized_quote_top1", "normalized_quote_top1_hit"),
        ("normalized_quote_top3", "normalized_quote_top3_hit"),
        ("normalized_quote_top5", "normalized_quote_top5_hit"),
        ("token_top1", "token_top1_hit"),
        ("token_top3", "token_top3_hit"),
        ("token_top5", "token_top5_hit"),
        ("gold_evidence_top1", "gold_evidence_top1_hit"),
        ("gold_evidence_top3", "gold_evidence_top3_hit"),
        ("gold_evidence_top5", "gold_evidence_top5_hit"),
        ("answerability_top5", "answerability_top5_hit"),
        ("evidence_sufficiency_top5", "evidence_sufficiency_top5_hit"),
    ]:
        count = sum(bool(getattr(result, attr)) for result in results)
        print(f"{label}: {count}/{total} = {count / total:.1%}")

    misses = [result for result in results if not result.token_top3_hit]
    if misses:
        print(f"\nTop3 token misses (showing {min(args.misses, len(misses))}/{len(misses)}):")
        for index, result in enumerate(misses[: args.misses], start=1):
            print(f"- miss #{index}")
            print(f"  best_quote_overlap: {result.best_quote_overlap:.3f}")
            print(f"  chunks: {result.top_chunk_ids[:3]}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        raise
