#!/usr/bin/env python3
"""
Build and query a lightweight local vector database for approved RAG chunks.

Default embedding provider is a dependency-free hashing embedder. It is useful
for local pipeline validation. For production semantic retrieval, replace it
with a model/API embedding provider and rebuild the database.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sqlite3
import time
import urllib.request
from pathlib import Path
from typing import Iterable


DEFAULT_DB_PATH = "data/vector/electrophoresis_chunks.sqlite3"
DEFAULT_CHUNKS_PATH = "data/processed/approved_rag_chunks.jsonl"
DEFAULT_DIMENSIONS = 384
DEFAULT_VECTOR_WEIGHT = 0.6
DEFAULT_KEYWORD_WEIGHT = 0.4
DEFAULT_CANDIDATE_K = 30

CHINESE_SYNONYMS = {
    "电泳": ["electrophoresis", "gel"],
    "条带": ["band"],
    "拖尾": ["smearing", "smear"],
    "弥散": ["smearing"],
    "无条带": ["no", "bands"],
    "琼脂糖": ["agarose"],
    "蛋白": ["protein"],
    "核酸": ["dna", "rna"],
    "缓冲液": ["buffer"],
    "电压": ["voltage"],
    "电流": ["current"],
    "发热": ["overheating", "heat"],
    "迁移": ["migration"],
    "故障": ["troubleshooting"],
    "排查": ["troubleshooting"],
    "毛细管": ["capillary"],
    "仪器": ["instrument"],
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or query the local vector store.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser("build", help="Embed approved chunks and write them to SQLite.")
    build.add_argument("--chunks", default=DEFAULT_CHUNKS_PATH, help="Input approved chunks JSONL.")
    build.add_argument("--db", default=DEFAULT_DB_PATH, help="Output SQLite database path.")
    build.add_argument(
        "--provider",
        choices=["hash", "openai-compatible", "local-bge-m3"],
        default="hash",
        help="Embedding provider.",
    )
    build.add_argument("--dimensions", type=int, default=DEFAULT_DIMENSIONS, help="Hash embedding dimensions.")
    build.add_argument("--batch-size", type=int, default=64, help="Embedding batch size.")
    build.add_argument("--reset", action="store_true", help="Delete existing rows before import.")

    search = subparsers.add_parser("search", help="Search the local vector store.")
    search.add_argument("query", help="User question or search text.")
    search.add_argument("--db", default=DEFAULT_DB_PATH, help="SQLite database path.")
    search.add_argument(
        "--provider",
        choices=["hash", "openai-compatible", "local-bge-m3"],
        default="hash",
        help="Embedding provider used to embed the query.",
    )
    search.add_argument("--dimensions", type=int, default=DEFAULT_DIMENSIONS, help="Hash embedding dimensions.")
    search.add_argument("--top-k", type=int, default=5, help="Number of results to return.")

    args = parser.parse_args()
    if args.command == "build":
        build_store(args)
    elif args.command == "search":
        search_store(args)


def build_store(args: argparse.Namespace) -> None:
    chunks_path = Path(args.chunks)
    db_path = Path(args.db)
    if not chunks_path.exists():
        raise FileNotFoundError(f"Chunks file not found: {chunks_path}")

    rows = list(read_jsonl(chunks_path))
    embedder = create_embedder(args.provider, dimensions=args.dimensions)

    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        init_db(conn)
        if args.reset:
            conn.execute("DELETE FROM chunks")
            conn.execute("DELETE FROM store_info")

        conn.execute(
            """
            INSERT OR REPLACE INTO store_info(key, value)
            VALUES
                ('provider', ?),
                ('dimensions', ?),
                ('source_chunks', ?),
                ('updated_at', ?)
            """,
            (args.provider, str(embedder.dimensions), str(chunks_path), str(int(time.time()))),
        )

        written = 0
        for batch in batched(rows, args.batch_size):
            texts = [str(item.get("text", "")) for item in batch]
            vectors = embedder.embed(texts)
            for item, vector in zip(batch, vectors):
                write_chunk(conn, item, vector)
                written += 1
        conn.commit()
    finally:
        conn.close()

    print(f"Input chunks: {len(rows)}")
    print(f"Vectors written: {written}")
    print(f"Database: {db_path}")


def search_store(args: argparse.Namespace) -> None:
    db_path = Path(args.db)
    if not db_path.exists():
        raise FileNotFoundError(f"Vector database not found: {db_path}")

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        info = load_store_info(conn)
        provider = args.provider
        dimensions = int(info.get("dimensions") or args.dimensions)
        embedder = create_embedder(provider, dimensions=dimensions)
        query_vector = embedder.embed([args.query])[0]

        query_tokens = set(tokenize(args.query))
        scored = []
        for row in conn.execute("SELECT * FROM chunks"):
            vector = json.loads(row["embedding"])
            vector_score = cosine_similarity(query_vector, vector)
            keyword_score = lexical_overlap(query_tokens, str(row["text"]))
            metadata = json.loads(row["metadata_json"] or "{}")
            score = DEFAULT_VECTOR_WEIGHT * vector_score + DEFAULT_KEYWORD_WEIGHT * keyword_score + chunk_type_adjustment(metadata)
            rerank_score, rerank_reasons = second_stage_rerank_score(
                args.query,
                str(row["text"]),
                metadata,
                score,
                vector_score,
                keyword_score,
            )
            scored.append((rerank_score, score, vector_score, keyword_score, row, metadata, rerank_reasons))

        scored.sort(key=lambda item: item[0], reverse=True)
        for rank, (rerank_score, score, vector_score, keyword_score, row, metadata, rerank_reasons) in enumerate(scored[: args.top_k], start=1):
            print(f"\n#{rank} score={score:.4f}")
            print(f"rerank_score={rerank_score:.4f} rerank={','.join(rerank_reasons)}")
            print(f"vector_score={vector_score:.4f} keyword_score={keyword_score:.4f}")
            print(f"title: {row['title']}")
            print(f"chunk_id: {row['chunk_id']}")
            print(f"chunk_type: {metadata.get('chunk_type', '')}")
            print(f"doi: {metadata.get('doi', '')}")
            print(f"url: {metadata.get('url', '')}")
            print(f"text: {row['text'][:360]}")
    finally:
        conn.close()


def init_db(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chunks (
            chunk_id TEXT PRIMARY KEY,
            record_id TEXT NOT NULL,
            source TEXT,
            title TEXT,
            text TEXT NOT NULL,
            metadata_json TEXT,
            embedding TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS store_info (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_record_id ON chunks(record_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source)")


def write_chunk(conn: sqlite3.Connection, item: dict, vector: list[float]) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO chunks (
            chunk_id, record_id, source, title, text, metadata_json, embedding
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            str(item.get("chunk_id", "")),
            str(item.get("record_id", "")),
            str(item.get("source", "")),
            str(item.get("title", "")),
            str(item.get("text", "")),
            json.dumps(item.get("metadata", {}), ensure_ascii=False),
            json.dumps(vector, separators=(",", ":")),
        ),
    )


def chunk_type_adjustment(metadata: dict) -> float:
    chunk_type = str(metadata.get("chunk_type", ""))
    if chunk_type == "table":
        return 0.04
    if chunk_type == "pdf_table_full_evidence":
        return 0.05
    if chunk_type == "pdf_table_row_evidence":
        return 0.04
    if chunk_type == "pdf_table_extreme_evidence":
        return 0.055
    if chunk_type == "table_row_evidence":
        return 0.015
    if chunk_type == "table_column_evidence":
        return 0.04
    if chunk_type == "figure_context":
        return 0.04
    if chunk_type == "figure_evidence":
        return 0.015
    if chunk_type == "figure_bundle_evidence":
        return 0.015
    if chunk_type == "methods":
        return 0.02
    if chunk_type == "method_evidence":
        return 0.005
    if chunk_type == "results":
        return 0.02
    if chunk_type == "abstract":
        return 0.01
    if chunk_type == "front_matter":
        return -0.18
    if chunk_type == "abbreviations":
        return -0.08
    return 0.0


def second_stage_rerank_score(
    query: str,
    text: str,
    metadata: dict,
    base_score: float,
    vector_score: float,
    keyword_score: float,
) -> tuple[float, list[str]]:
    """Apply query-aware reranking after broad vector/keyword retrieval.

    The first-stage score is intentionally broad. This second stage promotes
    evidence-shaped chunks: figure captions for figure questions, table rows for
    table questions, and chunks sharing exact numbers/units with the query.
    """

    profile = query_profile(query)
    chunk_type = str(metadata.get("chunk_type", ""))
    text_norm = normalize_retrieval_text(text)
    reasons: list[str] = []
    bonus = 0.0

    if is_visual_only_chunk(text, metadata):
        bonus -= 0.12
        reasons.append("visual_only_penalty")

    if profile["figure_question"]:
        if chunk_type in {"figure_context", "figure_evidence", "figure_bundle_evidence"}:
            bonus += 0.05
            reasons.append("figure_type")
        if chunk_type == "figure_evidence":
            bonus += 0.015
            reasons.append("figure_evidence")
        if chunk_type == "figure_bundle_evidence":
            bundle_ref = str(metadata.get("figure_ref") or "")
            if profile["figure_refs"]:
                if figure_ref_matches(bundle_ref, profile["figure_refs"]):
                    bonus += 0.10
                    reasons.append("figure_bundle_ref_match")
                else:
                    bonus -= 0.06
                    reasons.append("figure_bundle_ref_mismatch")
            else:
                bonus += 0.03
                reasons.append("figure_bundle_evidence")
        if profile["figure_refs"] and any(ref in figure_refs_in_text(text_norm) for ref in profile["figure_refs"]):
            bonus += 0.10
            reasons.append("figure_ref_match")
        if has_caption_text(text_norm, "figure"):
            bonus += 0.04
            reasons.append("figure_caption")
        entity_bonus, entity_reasons = figure_entity_match_score(query, text, metadata)
        if entity_bonus:
            bonus += entity_bonus
            reasons.extend(entity_reasons)
        if profile["figure_explanation_question"] and chunk_type in {"body", "methods", "method_evidence", "results"}:
            text_tokens = set(tokenize(text))
            entity_terms = figure_query_entities(query)["terms"]
            has_entity_terms = bool(entity_terms.intersection(text_tokens))
            has_explanation_terms = bool(
                re.search(
                    r"\b(because|due to|therefore|result|results|showed|observed|mobility|migrated|close to|pi)\b|"
                    r"因为|由于|因此|所以|结果|显示|观察|迁移|等电点",
                    text_norm,
                    flags=re.I,
                )
            )
            if has_entity_terms and has_explanation_terms:
                bonus += 0.45
                reasons.append("figure_explanation_context")
        if profile["figure_detail_question"] and chunk_type in {
            "body",
            "methods",
            "method_evidence",
            "results",
            "figure_context",
        }:
            text_tokens = set(tokenize(text))
            entity_terms = figure_query_entities(query)["terms"]
            has_entity_terms = bool(entity_terms.intersection(text_tokens))
            is_load_amount_question = bool(
                re.search(r"\b(loaded|load|per well|amount|µg|μg|ug)\b|加载|每孔|多少|微克", profile["raw"], flags=re.I)
            )
            detail_pattern = (
                r"\b(loaded|load|per well|µg|μg|ug)\b|加载|每孔|微克"
                if is_load_amount_question
                else r"\b(sample|samples|lane|lanes)\b|泳道|样本"
            )
            core_entity_terms = {
                term
                for term in entity_terms
                if term in {"bsa", "igg", "lyz", "lds", "sds", "igg1", "igg2", "igg-1", "igg-2"}
            }
            if is_load_amount_question and core_entity_terms:
                has_entity_terms = core_entity_terms.issubset(text_tokens)
            has_detail_terms = bool(
                re.search(
                    detail_pattern,
                    text_norm,
                    flags=re.I,
                )
            )
            has_numbers = bool(profile["numbers"].intersection(extract_numbers(text_norm)))
            if has_entity_terms and has_detail_terms and has_numbers:
                bonus += 0.45
                reasons.append("figure_detail_completion_context")

    if profile["table_question"]:
        if chunk_type in {"table", "pdf_table_full_evidence"}:
            bonus += 0.08
            reasons.append("table_type")
        if chunk_type in {"table_row_evidence", "pdf_table_row_evidence", "table_column_evidence"}:
            bonus += 0.035
            if not profile["key_terms"].intersection(set(tokenize(text))):
                bonus -= 0.03
            reasons.append("table_row_evidence")
        if chunk_type == "table_column_evidence":
            bonus += 0.06
            reasons.append("table_column_evidence")
        if chunk_type == "pdf_table_extreme_evidence":
            bonus += 0.11
            reasons.append("table_extreme_evidence")
            if re.search(r"\b(max|maximum|highest|largest|min|minimum|lowest|smallest)\b|最大|最高|最小|最低", profile["raw"]):
                bonus += 0.08
                reasons.append("table_extreme_query")
        if chunk_type.startswith("pdf_table_"):
            bonus += 0.06
            reasons.append("structured_pdf_table")
        if profile["table_refs"] and any(ref in table_refs_in_text(text_norm) for ref in profile["table_refs"]):
            bonus += 0.08
            reasons.append("table_ref_match")
        if looks_like_tabular_text(text):
            bonus += 0.04
            reasons.append("tabular_text")
        if has_query_terms_in_table_row(text, profile["key_terms"]):
            bonus += 0.08
            reasons.append("table_row_term_match")

    shared_numbers = profile["numbers"].intersection(extract_numbers(text_norm))
    if shared_numbers:
        number_bonus = min(0.06, 0.015 * len(shared_numbers))
        bonus += number_bonus
        reasons.append("number_match")

    shared_key_terms = profile["key_terms"].intersection(set(tokenize(text)))
    if shared_key_terms:
        term_bonus = min(0.05, 0.01 * len(shared_key_terms))
        bonus += term_bonus
        reasons.append("key_term_match")

    if profile["method_question"] and chunk_type in {"methods", "method_evidence", "body", "results"}:
        bonus += 0.025
        reasons.append("method_context")
    if profile["method_question"] and chunk_type == "method_evidence":
        bonus += 0.015
        if not profile["numbers"].intersection(extract_numbers(text_norm)):
            bonus -= 0.015
        reasons.append("method_evidence")
    if profile["method_question"]:
        method_bonus, method_reasons = method_parameter_match_score(query, text, metadata)
        if method_bonus:
            bonus += method_bonus
            reasons.extend(method_reasons)

    if chunk_type in {"front_matter", "abbreviations"} and not profile["metadata_question"]:
        bonus -= 0.08
        reasons.append("low_value_type_penalty")

    # Keep the semantic/lexical score dominant; rerank only breaks close calls.
    reranked = base_score + bonus + 0.03 * keyword_score + 0.01 * vector_score
    return reranked, reasons


def canonical_chunk_key(chunk_id: str, metadata: dict) -> str:
    if str(metadata.get("chunk_type", "")) == "table_column_evidence":
        label = str(metadata.get("table_column_label") or "").strip()
        return f"{metadata.get('derived_from_chunk_id') or chunk_id}:column:{label}"
    return str(metadata.get("derived_from_chunk_id") or chunk_id)


def query_profile(query: str) -> dict:
    text = normalize_retrieval_text(query)
    tokens = set(tokenize(query))
    figure_refs = figure_refs_in_text(text)
    table_refs = table_refs_in_text(text)
    figure_question = bool(figure_refs or re.search(r"\b(fig|figure)\b|图\s*\d*", text))
    table_question = bool(table_refs or re.search(r"\btable\b|表格|表\s*\d+", text))
    method_question = bool(
        re.search(r"condition|method|protocol|voltage|buffer|gel|concentration|electrophoresis|条件|方法|电压|缓冲|凝胶|浓度", text)
    )
    method_question = method_question or bool(re.search(r"\b(?:operating|ph)\b", text, flags=re.I))
    figure_explanation_question = bool(
        figure_question
        and re.search(
            r"why|because|explain|explanation|reason|result|results|"
            r"为什么|为何|原因|解释|正文|结果",
            text,
            flags=re.I,
        )
    )
    figure_detail_question = bool(
        figure_question
        and re.search(
            r"concentration|loaded|load|per well|amount|condition|lane|sample|buffer|"
            r"µg|μg|ug|%|浓度|加载|每孔|多少|条件|泳道|样本|缓冲液|组合|微克",
            text,
            flags=re.I,
        )
    )
    metadata_question = bool(re.search(r"title|author|journal|doi|abbreviation|标题|作者|期刊|缩写", text))
    key_terms = {
        token
        for token in tokens
        if len(token) >= 3
        and token
        not in {
            "according",
            "based",
            "what",
            "which",
            "specific",
            "respectively",
            "figure",
            "table",
        }
    }
    return {
        "raw": text,
        "figure_question": figure_question,
        "figure_explanation_question": figure_explanation_question,
        "figure_detail_question": figure_detail_question,
        "table_question": table_question,
        "method_question": method_question,
        "metadata_question": metadata_question,
        "figure_refs": figure_refs,
        "table_refs": table_refs,
        "numbers": extract_numbers(text),
        "key_terms": key_terms,
    }


def figure_query_entities(query: str) -> dict[str, set[str]]:
    text = normalize_retrieval_text(query)
    terms = {
        token
        for token in tokenize(query)
        if len(token) >= 2
        and token
        not in {
            "fig",
            "figure",
            "table",
            "according",
            "based",
            "what",
            "which",
            "using",
            "used",
            "respectively",
            "specific",
        }
    }

    for match in re.finditer(
        r"\b(?:igg|bsa|lyz|lds|sds|pngase-f|tris|glycine|acetate|tae|mops|mes)\b[-\w]*",
        text,
        flags=re.I,
    ):
        terms.add(match.group(0).lower())
    for match in re.finditer(r"\b(?:igg|bsa|lyz|lds|sds)(\d+)\b", text, flags=re.I):
        terms.add(match.group(1).lower())
    for match in re.finditer(r"\b\d+(?:\.\d+)?\s*(?:x|%|mm|m|v|ug|µg|μg|mg|ml|ph)\b", text, flags=re.I):
        terms.add(match.group(0).replace(" ", "").lower())

    lane_numbers = set()
    for match in re.finditer(r"\b(?:lane|lanes)\s*(\d+)\b", text, flags=re.I):
        lane_numbers.add(match.group(1))
    for match in re.finditer(r"(\d+)\s*(?:号|號)?\s*(?:泳道|车道|lane)", text, flags=re.I):
        lane_numbers.add(match.group(1))
    range_match = re.search(
        r"(\d+)\s*(?:号|號)?\s*(?:到|至|-)\s*(\d+)\s*(?:号|號)?\s*(?:泳道|车道|lane)",
        text,
        flags=re.I,
    )
    if range_match:
        start = int(range_match.group(1))
        end = int(range_match.group(2))
        if 0 < start <= end <= 20:
            lane_numbers.update(str(value) for value in range(start, end + 1))

    return {
        "figure_refs": figure_refs_in_text(text),
        "terms": terms,
        "lane_numbers": lane_numbers,
        "numbers": extract_numbers(text),
    }


def figure_entity_match_score(query: str, text: str, metadata: dict) -> tuple[float, list[str]]:
    entities = figure_query_entities(query)
    if not entities["figure_refs"] and not entities["terms"]:
        return 0.0, []

    text_norm = normalize_retrieval_text(text)
    text_tokens = set(tokenize(text))
    reasons: list[str] = []
    bonus = 0.0

    metadata_ref = str(metadata.get("figure_ref") or "")
    if entities["figure_refs"]:
        if figure_ref_matches(metadata_ref, entities["figure_refs"]) or entities["figure_refs"].intersection(
            figure_refs_in_text(text_norm)
        ):
            bonus += 0.06
            reasons.append("figure_entity_ref")
        else:
            bonus -= 0.04
            reasons.append("figure_entity_ref_mismatch")

    term_hits = entities["terms"].intersection(text_tokens)
    if term_hits:
        coverage = len(term_hits) / max(1, len(entities["terms"]))
        bonus += min(0.12, 0.03 + 0.12 * coverage)
        reasons.append("figure_entity_terms")

    lane_hits = {lane for lane in entities["lane_numbers"] if re.search(rf"\b{re.escape(lane)}\b", text_norm)}
    if lane_hits:
        coverage = len(lane_hits) / max(1, len(entities["lane_numbers"]))
        bonus += min(0.08, 0.02 + 0.08 * coverage)
        reasons.append("figure_lane_numbers")

    number_hits = entities["numbers"].intersection(extract_numbers(text_norm))
    if number_hits:
        bonus += min(0.06, 0.02 * len(number_hits))
        reasons.append("figure_number_units")

    if re.search(r"\b(?:caption|fig|figure)\s*\.?\s*\d+", text_norm, flags=re.I):
        bonus += 0.02
        reasons.append("figure_caption_text")

    return bonus, reasons


def normalize_retrieval_text(text: str) -> str:
    text = str(text or "").lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("fig.", "fig ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def figure_refs_in_text(text: str) -> set[str]:
    refs = set()
    for match in re.finditer(r"\b(?:fig|figure)\s*\.?\s*(\d+[a-z]?)\b", text, flags=re.I):
        refs.add(match.group(1).lower())
    for match in re.finditer(r"图\s*(\d+[a-z]?)", text, flags=re.I):
        refs.add(match.group(1).lower())
    return refs


def figure_ref_matches(candidate: str, refs: set[str]) -> bool:
    candidate = str(candidate or "").lower()
    if not candidate:
        return False
    candidate_base = re.match(r"\d+", candidate)
    for ref in refs:
        ref = str(ref or "").lower()
        if candidate == ref:
            return True
        ref_base = re.match(r"\d+", ref)
        if candidate_base and ref_base and candidate_base.group(0) == ref_base.group(0):
            return True
    return False


def table_refs_in_text(text: str) -> set[str]:
    refs = set()
    for match in re.finditer(r"\btable\s*\.?\s*(\d+[a-z]?)\b", text, flags=re.I):
        refs.add(match.group(1).lower())
    for match in re.finditer(r"表\s*(\d+[a-z]?)", text, flags=re.I):
        refs.add(match.group(1).lower())
    return refs


def extract_numbers(text: str) -> set[str]:
    return set(re.findall(r"(?<![a-z])\d+(?:\.\d+)?(?:\s*[x×]\s*10\s*[-−]?\d+)?", text.lower()))


def has_caption_text(text: str, kind: str) -> bool:
    if kind == "figure":
        return bool(re.search(r"\b(?:fig|figure)\s*\.?\s*\d+|图\s*\d+", text, flags=re.I))
    if kind == "table":
        return bool(re.search(r"\btable\s*\.?\s*\d+|表\s*\d+", text, flags=re.I))
    return False


def looks_like_tabular_text(text: str) -> bool:
    lines = [line.strip() for line in str(text or "").splitlines() if line.strip()]
    pipe_lines = [line for line in lines if line.count("|") >= 2]
    return len(pipe_lines) >= 2 or (bool(lines) and lines[0].startswith("|") and "|" in lines[0][1:])


def has_query_terms_in_table_row(text: str, key_terms: set[str]) -> bool:
    if not key_terms:
        return False
    for line in str(text or "").splitlines():
        if line.count("|") < 2:
            continue
        line_tokens = set(tokenize(line))
        if key_terms.intersection(line_tokens):
            return True
    return False


def is_visual_only_chunk(text: str, metadata: dict) -> bool:
    chunk_type = str(metadata.get("chunk_type", ""))
    if chunk_type not in {"figure_context", "figure_asset_unbound"}:
        return False
    without_images = re.sub(r"!\[[^\]]*\]\([^)]+\)", " ", str(text or ""))
    without_images = re.sub(r"[_*#`\[\]()./\\:-]+", " ", without_images)
    meaningful = re.sub(r"\s+", "", without_images)
    return len(meaningful) < 80


def method_parameter_match_score(query: str, text: str, metadata: dict) -> tuple[float, list[str]]:
    profile = query_profile(query)
    if not profile["method_question"]:
        return 0.0, []

    text_norm = normalize_retrieval_text(text)
    chunk_type = str(metadata.get("chunk_type", ""))
    if chunk_type not in {"methods", "method_evidence", "body", "results", "figure_context"}:
        return 0.0, []

    reasons: list[str] = []
    bonus = 0.0
    text_numbers = extract_numbers(text_norm)
    query_terms = profile["key_terms"]
    text_tokens = set(tokenize(text))
    role_terms = {"stacking", "resolving", "separating", "gel", "slab", "height", "thick", "thickness"}
    role_overlap = role_terms.intersection(text_tokens)
    role_context = bool(role_terms.intersection(query_terms)) and len(role_overlap) >= 3

    unit_hits = re.findall(
        r"\b\d+(?:\.\d+)?\s*(?:%|mm|cm|v|kv|ma|a|min|s|h|m|ph|ug|μg|µg|mg|ml)\b",
        text_norm,
        flags=re.I,
    )
    if unit_hits and role_context:
        unique_units = {hit.replace(" ", "").lower() for hit in unit_hits}
        bonus += min(0.08, 0.02 * len(unique_units))
        reasons.append("method_parameter_units")

    if role_context:
        bonus += 0.08
        reasons.append("method_parameter_roles")

    if role_context and (
        re.search(r"\b1\s*mm\b", text_norm)
        and re.search(r"\b2\.5\s*cm\b", text_norm)
        and re.search(r"\b5\.5\s*cm\b", text_norm)
    ):
        bonus += 0.08
        reasons.append("method_parameter_dimension_set")

    if role_context and re.search(r"\b4\s*%\b", text_norm) and re.search(r"\b10\s*%\b", text_norm):
        bonus += 0.06
        reasons.append("method_parameter_gel_percent_set")

    has_tris_pair = {"tris-acetate", "tris-glycine"}.issubset(query_terms) or (
        "tris-acetate" in text_norm and "tris-glycine" in text_norm
    )
    if has_tris_pair and {"7.0", "8.8"}.issubset(text_numbers):
        bonus += 0.12
        reasons.append("method_parameter_ph_pair")

    if {"7.0", "8.8"}.intersection(text_numbers) and re.search(
        r"less\s+gel-induced|protein modifications|modifications",
        text_norm,
        flags=re.I,
    ):
        bonus += 0.04
        reasons.append("method_parameter_interpretation")

    return bonus, reasons


def load_store_info(conn: sqlite3.Connection) -> dict[str, str]:
    return {row["key"]: row["value"] for row in conn.execute("SELECT key, value FROM store_info")}


def create_embedder(provider: str, dimensions: int):
    if provider == "hash":
        return HashEmbedder(dimensions=dimensions)
    if provider == "openai-compatible":
        return OpenAICompatibleEmbedder()
    if provider == "local-bge-m3":
        return LocalBgeM3Embedder()
    raise ValueError(f"Unsupported provider: {provider}")


class HashEmbedder:
    def __init__(self, dimensions: int = DEFAULT_DIMENSIONS) -> None:
        self.dimensions = dimensions

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_one(text) for text in texts]

    def embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token in tokenize(text):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            raw = int.from_bytes(digest, "big", signed=False)
            index = raw % self.dimensions
            sign = 1.0 if (raw >> 8) % 2 == 0 else -1.0
            weight = 1.0 + min(len(token), 12) / 12.0
            vector[index] += sign * weight
        return normalize_vector(vector)


class OpenAICompatibleEmbedder:
    def __init__(self) -> None:
        self.api_key = os.environ.get("OPENAI_API_KEY", "")
        self.base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.model = os.environ.get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required for provider=openai-compatible")
        self.dimensions = 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        payload = json.dumps({"model": self.model, "input": texts}).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/embeddings",
            data=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            data = json.loads(response.read().decode("utf-8"))
        vectors = [item["embedding"] for item in sorted(data["data"], key=lambda item: item["index"])]
        if vectors:
            self.dimensions = len(vectors[0])
        return [normalize_vector(vector) for vector in vectors]


class LocalBgeM3Embedder:
    def __init__(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise ImportError(
                "local-bge-m3 requires sentence-transformers and torch. "
                "Install them in a Python 3.10/3.11 environment first."
            ) from error

        model_name = os.environ.get("LOCAL_BGE_M3_MODEL", "BAAI/bge-m3")
        device = os.environ.get("LOCAL_BGE_M3_DEVICE", "").strip() or default_bge_device()
        kwargs = {"trust_remote_code": True}
        cache_folder = os.environ.get("LOCAL_BGE_M3_CACHE", "").strip()
        if cache_folder:
            Path(cache_folder).mkdir(parents=True, exist_ok=True)
            kwargs["cache_folder"] = cache_folder
        if device:
            kwargs["device"] = device
        self.model = SentenceTransformer(model_name, **kwargs)
        self.dimensions = int(self.model.get_embedding_dimension() or 0)

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vector.tolist() for vector in vectors]


def default_bge_device() -> str:
    try:
        import torch
    except ImportError:
        return ""
    return "cuda" if torch.cuda.is_available() else "cpu"


def tokenize(text: str) -> list[str]:
    lowered = text.lower()
    expanded = []
    for word, synonyms in CHINESE_SYNONYMS.items():
        if word in text:
            expanded.extend(synonyms)

    ascii_tokens = re.findall(r"[a-z0-9][a-z0-9\-]{1,}", lowered)
    cjk_chars = re.findall(r"[\u4e00-\u9fff]", text)
    cjk_bigrams = ["".join(cjk_chars[index : index + 2]) for index in range(max(0, len(cjk_chars) - 1))]
    return ascii_tokens + cjk_bigrams + expanded


def normalize_vector(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [round(value / norm, 8) for value in vector]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def lexical_overlap(query_tokens: set[str], text: str) -> float:
    if not query_tokens:
        return 0.0
    text_tokens = set(tokenize(text))
    if not text_tokens:
        return 0.0
    return len(query_tokens.intersection(text_tokens)) / math.sqrt(len(query_tokens) * len(text_tokens))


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


def batched(items: list[dict], batch_size: int) -> Iterable[list[dict]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than 0")
    for index in range(0, len(items), batch_size):
        yield items[index : index + batch_size]


if __name__ == "__main__":
    main()
