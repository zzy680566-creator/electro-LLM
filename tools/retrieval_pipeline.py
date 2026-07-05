#!/usr/bin/env python3
"""Shared mainline retrieval pipeline for evaluation and generation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from eval_fulltext_qa import evaluate_one, load_chunks, parse_type_boosts
from vector_store import create_embedder


DEFAULT_CANDIDATE_K = 60
DEFAULT_SCOPE_DOC_K = 6
DEFAULT_TOKEN_THRESHOLD = 0.55
DEFAULT_VECTOR_WEIGHT = 0.7
DEFAULT_KEYWORD_WEIGHT = 0.3
DEFAULT_TYPE_BOOSTS = "table:0.04,figure_context:0.04,methods:0.02,results:0.02,abstract:0.01,abbreviations:-0.04"


@dataclass(frozen=True)
class RetrievedChunk:
    rank: int
    score: float
    base_score: float
    vector_score: float
    keyword_score: float
    rerank_reasons: list[str]
    chunk_id: str
    title: str
    text: str
    metadata: dict


def retrieve_mainline_chunks(
    question: str,
    db_path: Path,
    provider: str,
    top_k: int,
    candidate_k: int = DEFAULT_CANDIDATE_K,
    vector_weight: float = DEFAULT_VECTOR_WEIGHT,
    keyword_weight: float = DEFAULT_KEYWORD_WEIGHT,
    type_boosts: str = DEFAULT_TYPE_BOOSTS,
    scope_routing: bool = True,
    scope_doc_k: int = DEFAULT_SCOPE_DOC_K,
    token_threshold: float = DEFAULT_TOKEN_THRESHOLD,
) -> tuple[list[RetrievedChunk], dict]:
    rows, info = load_chunks(db_path)
    dimensions = int(info.get("dimensions") or 384)
    embedder = create_embedder(provider, dimensions=dimensions)
    result = evaluate_one(
        {
            "question": question,
            "answer": "",
            "quote": "",
            "type": "",
        },
        rows,
        embedder,
        top_k,
        candidate_k,
        token_threshold,
        vector_weight,
        keyword_weight,
        parse_type_boosts(type_boosts),
        scope_routing,
        scope_doc_k,
    )
    return [_chunk_from_detail(detail) for detail in result.top_details], result.route


def _chunk_from_detail(detail: dict) -> RetrievedChunk:
    metadata = {
        "doi": detail.get("doi", ""),
        "chunk_type": detail.get("chunk_type", ""),
        "section": detail.get("section", ""),
    }
    return RetrievedChunk(
        rank=int(detail.get("rank") or 0),
        score=float(detail.get("score") or 0.0),
        base_score=float(detail.get("base_score") or 0.0),
        vector_score=float(detail.get("vector_score") or 0.0),
        keyword_score=float(detail.get("keyword_score") or 0.0),
        rerank_reasons=list(detail.get("rerank_reasons") or []),
        chunk_id=str(detail.get("chunk_id") or ""),
        title=str(detail.get("title") or ""),
        text=str(detail.get("text_for_eval") or detail.get("text_preview") or ""),
        metadata=metadata,
    )
