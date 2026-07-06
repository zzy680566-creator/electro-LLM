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


DEFAULT_DB_PATH = "data/vector/rag_mainline_literature_plus_thermofisher_20260703_bge.sqlite3"
ROLLBACK_DB_PATH = "data/vector/rag_mainline_literature_frozen_20260630_bge.sqlite3"
DEFAULT_CHUNKS_PATH = "data/processed/approved_rag_chunks.jsonl"
DEFAULT_DIMENSIONS = 384
DEFAULT_VECTOR_WEIGHT = 0.6
DEFAULT_KEYWORD_WEIGHT = 0.4
DEFAULT_CANDIDATE_K = 30
MAX_FIGURE_BONUS = 0.20
MAX_METHOD_BONUS = 0.20

QUERY_TOPIC_PATTERNS = {
    "SDS-PAGE": [
        r"\bsds[-\s]?page\b",
        r"\blaemmli\b",
        r"\btris[-\s]?glycine\b",
        r"\btris[-\s]?acetate\b",
    ],
    "PAGE-casting": [
        r"\bpolyacrylamide\b",
        r"\bacrylamide\b",
        r"\baps\b",
        r"\btemed\b",
        r"\bgel\s+casting\b",
        r"\bstacking\s+gel\b",
        r"\bresolving\s+gel\b",
    ],
    "Western-transfer": [
        r"\bwestern\s+blot\b",
        r"\btransfer\b",
        r"\bpvdf\b",
        r"\bnitrocellulose\b",
        r"\belectrotransfer\b",
    ],
    "Native-PAGE": [r"\bnative\s+page\b", r"\bnative\s+gel\b"],
    "Blue-Native-PAGE": [r"\bblue\s+native\b", r"\bbn[-\s]?page\b", r"\bcoomassie\s+g[-\s]?250\b"],
    "IEF-2D": [r"\bisoelectric\s+focusing\b", r"\bief\b", r"\b2[-\s]?d\b", r"\bipg\b"],
    "staining-imaging": [r"\bstain(?:ing)?\b", r"\bcoomassie\b", r"\bsilver\s+stain\b", r"\bimaging\b"],
    "agarose-DNA": [r"\bagarose\b", r"\bdna\b", r"\btae\b", r"\btbe\b", r"\bethidium\b"],
    "RNA-denaturing-gel": [r"\brna\b", r"\bformaldehyde\b", r"\bdenaturing\s+agarose\b"],
    "PFGE": [r"\bpfge\b", r"\bpulsed[-\s]?field\b", r"\bchef\b", r"\bdna\s+plug\b"],
    "capillary-electrophoresis": [r"\bcapillary\s+electrophoresis\b", r"\bce[-\s]?sds\b"],
    "microchip-electrophoresis": [r"\bmicrochip\b", r"\bmicrofluidic\b", r"\bmicrofabricated\b"],
    "clinical-electrophoresis": [r"\bserum\s+protein\b", r"\bimmunofixation\b", r"\bhemoglobin\b"],
    "safety-SOP": [r"\bsafety\b", r"\bhazard\b", r"\bhigh\s+voltage\b", r"\bwaste\s+disposal\b"],
}

QUERY_INTENT_PATTERNS = {
    "protocol": [r"\bprotocol\b", r"\bprocedure\b", r"\bmethod\b", r"\bcondition\b"],
    "troubleshooting": [
        r"\btroubleshoot(?:ing)?\b",
        r"\bsmear(?:ing)?\b",
        r"\bweak\s+bands?\b",
        r"\bno\s+bands?\b",
        r"\bhigh\s+background\b",
        r"\bfix\b",
        r"\bsolve\b",
        r"\u6392\u67e5",
        r"\u89e3\u51b3",
        r"\u600e\u4e48\u529e",
    ],
    "optimization": [r"\boptimi[sz]", r"\bimprov", r"\badjust", r"\beffect\s+of\b"],
    "comparison": [r"\bcompar", r"\bversus\b", r"\bvs\.?\b"],
    "application": [r"\bapplication\b", r"\banalys", r"\bidentification\b"],
    "review": [r"\breview\b", r"\boverview\b", r"\bchapter\b"],
    "safety": [r"\bsafety\b", r"\bhazard\b", r"\btoxicity\b", r"\bppe\b"],
}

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
            metadata.setdefault("title", str(row["title"] or ""))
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
    general_bonus = 0.0
    figure_bonus = 0.0
    method_bonus_total = 0.0
    table_bonus = 0.0

    if is_visual_only_chunk(text, metadata):
        general_bonus -= 0.12
        reasons.append("visual_only_penalty")

    if profile["figure_question"]:
        if profile["figure_refs"]:
            metadata_ref = str(metadata.get("figure_ref") or "").strip()
            candidate_refs = anchor_refs_for_candidate("figure", text_norm, metadata)
            if any(figure_ref_matches(ref, profile["figure_refs"]) for ref in candidate_refs):
                reasons.append("figure_anchor_ref_match")
                general_bonus += 0.025
                reasons.append("figure_ref_alignment")
            elif candidate_refs:
                general_bonus -= 0.09
                reasons.append("figure_anchor_ref_mismatch")
                reasons.append("figure_ref_mismatch_penalty")
        if chunk_type in {"figure_context", "figure_evidence", "figure_bundle_evidence"}:
            figure_bonus += 0.05
            reasons.append("figure_type")
        if chunk_type == "figure_evidence":
            figure_bonus += 0.015
            reasons.append("figure_evidence")
        if chunk_type == "figure_bundle_evidence":
            bundle_ref = str(metadata.get("figure_ref") or "")
            if profile["figure_refs"]:
                if figure_ref_matches(bundle_ref, profile["figure_refs"]):
                    figure_bonus += 0.10
                    reasons.append("figure_bundle_ref_match")
                else:
                    figure_bonus -= 0.06
                    reasons.append("figure_bundle_ref_mismatch")
            else:
                figure_bonus += 0.03
                reasons.append("figure_bundle_evidence")
        if profile["figure_refs"] and any(ref in figure_refs_in_text(text_norm) for ref in profile["figure_refs"]):
            figure_bonus += 0.10
            reasons.append("figure_ref_match")
        if has_caption_text(text_norm, "figure"):
            figure_bonus += 0.04
            reasons.append("figure_caption")
        entity_bonus, entity_reasons = figure_entity_match_score(query, text, metadata)
        if entity_bonus:
            figure_bonus += entity_bonus
            reasons.extend(entity_reasons)
        if profile["figure_explanation_question"] and chunk_type in {"body", "methods", "method_evidence", "results"}:
            text_tokens = set(tokenize(text))
            entity_terms = figure_query_entities(query)["terms"]
            has_entity_terms = bool(entity_terms.intersection(text_tokens))
            has_explanation_terms = bool(
                re.search(
                    r"\b(because|due to|therefore|result|results|showed|observed|indicates|mobility|migrated|close to|pi)\b|"
                    r"因为|由于|因此|所以|结果|显示|观察|迁移|等电点",
                    text_norm,
                    flags=re.I,
                )
            )
            if has_entity_terms and has_explanation_terms:
                figure_bonus += 0.20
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
                figure_bonus += 0.20
                reasons.append("figure_detail_completion_context")
        if profile["buffer_recipe_question"] and chunk_type in {
            "figure_context",
            "figure_evidence",
            "figure_bundle_evidence",
        }:
            has_recipe_units = bool(re.search(r"\b\d+(?:\.\d+)?\s*(?:mm|%)\b|\bph\s*\d", text_norm, flags=re.I))
            if not has_recipe_units:
                general_bonus -= 0.08
                reasons.append("buffer_recipe_missing_composition")

    if profile["table_question"]:
        if chunk_type in {"table", "pdf_table_full_evidence"}:
            table_bonus += 0.08
            reasons.append("table_type")
        if chunk_type in {"table_row_evidence", "pdf_table_row_evidence", "table_column_evidence"}:
            table_bonus += 0.035
            if not profile["key_terms"].intersection(set(tokenize(text))):
                table_bonus -= 0.03
            reasons.append("table_row_evidence")
        if chunk_type == "table_column_evidence":
            table_bonus += 0.06
            reasons.append("table_column_evidence")
        if chunk_type == "pdf_table_extreme_evidence":
            table_bonus += 0.11
            reasons.append("table_extreme_evidence")
            if re.search(r"\b(max|maximum|highest|largest|min|minimum|lowest|smallest)\b|最大|最高|最小|最低", profile["raw"]):
                table_bonus += 0.08
                reasons.append("table_extreme_query")
        if chunk_type.startswith("pdf_table_"):
            table_bonus += 0.06
            reasons.append("structured_pdf_table")
        if profile["table_refs"]:
            candidate_refs = anchor_refs_for_candidate("table", text_norm, metadata)
            if any(table_ref_matches(ref, profile["table_refs"]) for ref in candidate_refs):
                table_bonus += 0.18
                reasons.append("table_anchor_ref_match")
            elif candidate_refs and chunk_type in {
                "table",
                "table_row_evidence",
                "table_column_evidence",
                "pdf_table_full_evidence",
                "pdf_table_row_evidence",
                "pdf_table_extreme_evidence",
            }:
                table_bonus -= 0.14
                reasons.append("table_anchor_ref_mismatch")
            if any(table_ref_matches(ref, profile["table_refs"]) for ref in table_refs_in_text(text_norm)):
                table_bonus += 0.08
                reasons.append("table_ref_match")
        if looks_like_tabular_text(text):
            table_bonus += 0.04
            reasons.append("tabular_text")
        if has_query_terms_in_table_row(text, profile["key_terms"]):
            table_bonus += 0.08
            reasons.append("table_row_term_match")

    if profile["buffer_recipe_question"] and chunk_type in {
        "table",
        "table_row_evidence",
        "pdf_table_full_evidence",
        "pdf_table_row_evidence",
    }:
        text_buffer_refs = buffer_refs_in_text(text_norm)
        same_buffer_ref = bool(profile["buffer_refs"].intersection(text_buffer_refs))
        has_composition_units = bool(re.search(r"\b\d+(?:\.\d+)?\s*(?:mm|%)\b|\bph\s*\d", text_norm, flags=re.I))
        if same_buffer_ref or has_composition_units:
            table_bonus += 0.11
            reasons.append("buffer_recipe_table_evidence")
        if same_buffer_ref and has_composition_units:
            table_bonus += 0.04
            reasons.append("buffer_recipe_composition_units")

    if profile["unit_definition_question"]:
        query_tokens = set(tokenize(query))
        text_tokens = set(tokenize(text))
        entity_terms = {"mobility", "mobilities", "迁移率"}.intersection(query_tokens)
        has_entity_term = bool(entity_terms.intersection(text_tokens)) or (
            "mobility" in query_tokens and "mobilities" in text_tokens
        )
        has_unit_expression = bool(
            re.search(
                r"\b(?:tu|tiselius)\b|10\s*(?:\^|[-−]\s*)\d+|"
                r"\bm\s*\^?\s*2\s*v\s*\^?\s*[-−]?\s*1\s*s\s*\^?\s*[-−]?\s*1\b",
                text_norm,
                flags=re.I,
            )
        )
        if has_entity_term and has_unit_expression:
            general_bonus += 0.06
            reasons.append("unit_definition_preference")

    if re.search(
        r"\b(?:methods?\s+chapter|chapter|unit|protocol|procedure)\b|章节|方法章节|规程",
        profile["raw"],
        flags=re.I,
    ):
        title_section = normalize_retrieval_text(
            " ".join(str(metadata.get(field, "")) for field in ("title", "section"))
        )
        has_document_type_signal = bool(
            re.search(
                r"\b(?:chapter|unit|protocol|procedure|methods?\s+chapter|current\s+protocols?)\b",
                f"{title_section} {text_norm}",
                flags=re.I,
            )
        )
        if has_document_type_signal:
            general_bonus += 0.07
            reasons.append("document_type_alignment")

    if re.search(
        r"\b(?:purposes?|used\s+for|used\s+to|what\s+(?:is|are).+used\s+for|determine|verify|purify)\b|"
        r"用途|目的|用于|用来",
        profile["raw"],
        flags=re.I,
    ):
        purpose_terms = {
            "determine",
            "verify",
            "purify",
            "assess",
            "identify",
            "separate",
            "separation",
            "calculate",
            "calculation",
        }
        purpose_hits = purpose_terms.intersection(set(tokenize(text_norm)))
        has_used_to_phrase = bool(re.search(r"\b(?:procedure|technique|method|protocol)\s+is\s+used\s+to\b", text_norm))
        if has_used_to_phrase and len(purpose_hits) >= 2:
            general_bonus += min(0.11, 0.05 + 0.02 * len(purpose_hits))
            reasons.append("purpose_answer_alignment")

    if re.search(r"\b(?:explanation|explain|why|reason|caused?|because|due to|proposed)\b", profile["raw"], flags=re.I):
        has_causal_text = bool(
            re.search(
                r"\b(?:caused?|because|due to|indicate|indicates|attributed|explained|saturation|adsorption|therefore)\b",
                text_norm,
                flags=re.I,
            )
        )
        if has_causal_text and chunk_type in {"results", "body", "methods"}:
            general_bonus += 0.06
            reasons.append("causal_explanation_preference")

    shared_numbers = profile["numbers"].intersection(extract_numbers(text_norm))
    if shared_numbers:
        number_bonus = min(0.06, 0.015 * len(shared_numbers))
        general_bonus += number_bonus
        reasons.append("number_match")

    shared_key_terms = profile["key_terms"].intersection(set(tokenize(text)))
    if shared_key_terms:
        term_bonus = min(0.05, 0.01 * len(shared_key_terms))
        general_bonus += term_bonus
        reasons.append("key_term_match")

    entity_bonus, entity_reasons = entity_alignment_score(query, text, metadata)
    if entity_bonus or entity_reasons:
        general_bonus += entity_bonus
        reasons.extend(entity_reasons)

    if profile["method_question"] and chunk_type in {"methods", "method_evidence", "body", "results"}:
        method_bonus_total += 0.025
        reasons.append("method_context")
    if profile["method_question"] and chunk_type == "method_evidence":
        method_bonus_total += 0.015
        if not profile["numbers"].intersection(extract_numbers(text_norm)):
            method_bonus_total -= 0.015
        reasons.append("method_evidence")
    if profile["method_question"]:
        method_parameter_bonus, method_reasons = method_parameter_match_score(query, text, metadata)
        if method_parameter_bonus:
            method_bonus_total += method_parameter_bonus
            reasons.extend(method_reasons)

    if chunk_type in {"front_matter", "abbreviations"} and not profile["metadata_question"]:
        general_bonus -= 0.08
        reasons.append("low_value_type_penalty")

    layer_bonus, layer_reasons = evidence_layer_match_score(profile, metadata)
    if layer_bonus:
        general_bonus += layer_bonus
        reasons.extend(layer_reasons)

    tag_bonus, tag_reasons = tag_match_score(profile, metadata)
    if tag_bonus:
        general_bonus += tag_bonus
        reasons.extend(tag_reasons)

    manual_bonus, manual_reasons = manual_source_match_score(profile, text, metadata)
    if manual_bonus:
        general_bonus += manual_bonus
        reasons.extend(manual_reasons)

    bonus = (
        general_bonus
        + min(MAX_FIGURE_BONUS, figure_bonus)
        + min(MAX_METHOD_BONUS, method_bonus_total)
        + table_bonus
    )
    # Keep the semantic/lexical score dominant; rerank only breaks close calls.
    reranked = base_score + bonus + 0.03 * keyword_score + 0.01 * vector_score
    return reranked, reasons


def canonical_chunk_key(chunk_id: str, metadata: dict) -> str:
    if str(metadata.get("chunk_type", "")) == "table_column_evidence":
        label = str(metadata.get("table_column_label") or "").strip()
        return f"{metadata.get('derived_from_chunk_id') or chunk_id}:column:{label}"
    return str(metadata.get("derived_from_chunk_id") or chunk_id)


def manual_source_match_score(profile: dict, text: str, metadata: dict) -> tuple[float, list[str]]:
    """Boost vendor FAQ/troubleshooting evidence only for explicit troubleshooting questions."""
    intent = manual_query_intent(profile)
    if not intent:
        return 0.0, []

    text_norm = normalize_retrieval_text(text)
    title_section = normalize_retrieval_text(
        " ".join(str(metadata.get(field, "")) for field in ("title", "section", "chunk_id", "record_id"))
    )
    combined = f"{title_section} {text_norm}"
    chunk_type = str(metadata.get("chunk_type", ""))
    record_source = str(metadata.get("record_source", "")).lower()
    source_type = str(metadata.get("source_type", "")).lower()
    url = str(metadata.get("url") or metadata.get("original_url") or "").lower()
    chunk_id = str(metadata.get("chunk_id", "")).lower()

    is_vendor_manual = bool(
        record_source.startswith("vendor_")
        or source_type.startswith("vendor_")
        or chunk_id.startswith("thermofisher_")
        or "thermofisher.com/tfs-assets" in url
        or "thermo fisher" in title_section
    )
    if not is_vendor_manual:
        return 0.0, []

    query_terms = set(profile.get("key_terms") or [])
    text_tokens = set(tokenize(combined))
    shared_terms = query_terms.intersection(text_tokens)
    reasons = [f"manual_{intent}_intent", "manual_vendor_source"]
    bonus = 0.045

    if intent == "troubleshooting_or_material":
        if chunk_type in {"table", "table_row_evidence", "body", "troubleshooting"}:
            bonus += 0.045
            reasons.append("manual_troubleshooting_evidence")
        if len(shared_terms) >= 2:
            bonus += min(0.04, 0.01 * len(shared_terms))
            reasons.append("manual_troubleshooting_entity_match")

    return min(0.18, bonus), reasons


def manual_query_intent(profile: dict) -> str:
    text = str(profile.get("raw") or "")
    if re.search(
        r"\b(?:smiling bands?|western transfer|protein blotting|western blotting|western blot|"
        r"poor western blot signal|high western blot background|ecl detection|blocking reagent|transfer buffer|"
        r"wavy dye fronts?|no current)\b",
        text,
        flags=re.I,
    ):
        return "troubleshooting_or_material"
    return ""


def evidence_layer_match_score(profile: dict, metadata: dict) -> tuple[float, list[str]]:
    query_layers = profile.get("query_layers") or {}
    evidence_scores = metadata.get("evidence_layer_scores") or {}
    evidence_layers = set(metadata.get("evidence_layers") or [])
    if not query_layers or not (evidence_scores or evidence_layers):
        return 0.0, []

    weights = {
        "fix": 0.035,
        "symptom": 0.025,
        "cause": 0.025,
        "parameter": 0.0,
    }
    bonus = 0.0
    reasons: list[str] = []
    for layer, weight in weights.items():
        if weight <= 0:
            continue
        query_score = float(query_layers.get(layer) or 0.0)
        if query_score <= 0:
            continue
        evidence_score = float(evidence_scores.get(layer) or (0.5 if layer in evidence_layers else 0.0))
        if evidence_score <= 0:
            continue
        bonus += weight * min(1.0, query_score) * min(1.0, evidence_score)
        reasons.append(f"layer_{layer}_match")
    return bonus, reasons


def tag_match_score(profile: dict, metadata: dict) -> tuple[float, list[str]]:
    query_topics = set(profile.get("query_topic_tags") or [])
    query_intents = set(profile.get("query_intent_tags") or [])
    if not query_topics and not query_intents:
        return 0.0, []

    chunk_topics = set(metadata.get("topic_tags") or [])
    document_topics = set(metadata.get("document_topic_tags") or [])
    chunk_intents = set(metadata.get("intent_tags") or [])
    document_intents = set(metadata.get("document_intent_tags") or [])

    bonus = 0.0
    reasons: list[str] = []
    for tag in sorted(query_topics & chunk_topics):
        bonus += 0.045
        reasons.append(f"topic_{tag}_match")
    for tag in sorted((query_topics - chunk_topics) & document_topics):
        bonus += 0.025
        reasons.append(f"document_topic_{tag}_match")
    for tag in sorted(query_intents & chunk_intents):
        bonus += 0.035
        reasons.append(f"intent_{tag}_match")
    for tag in sorted((query_intents - chunk_intents) & document_intents):
        bonus += 0.015
        reasons.append(f"document_intent_{tag}_match")
    return min(0.12, bonus), reasons


def classify_query_tags(text: str, patterns: dict[str, list[str]]) -> list[str]:
    normalized = normalize_retrieval_text(text)
    tags = []
    for tag, tag_patterns in patterns.items():
        if any(re.search(pattern, normalized, flags=re.I) for pattern in tag_patterns):
            tags.append(tag)
    return tags


def classify_query_layers(
    text: str,
    method_question: bool,
    buffer_recipe_question: bool,
    table_question: bool,
) -> dict[str, float]:
    normalized = normalize_retrieval_text(text)
    scores = {
        "symptom": 0.0,
        "cause": 0.0,
        "fix": 0.0,
        "parameter": 0.0,
    }
    patterns = {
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
            r"\u6761\u5e26",
            r"\u62d6\u5c3e",
            r"\u5f25\u6563",
            r"\u65e0\u6761\u5e26",
            r"\u5f31\u5e26",
            r"\u80cc\u666f\u9ad8",
        ],
        "cause": [
            r"\bwhy\b",
            r"\breason\b",
            r"\bmechanism\b",
            r"\bcause[sd]?\b",
            r"\bbecause\b",
            r"\bdue\s+to\b",
            r"\bresult(?:s|ed)?\s+from\b",
            r"\u4e3a\u4ec0\u4e48",
            r"\u539f\u56e0",
            r"\u673a\u5236",
            r"\u5bfc\u81f4",
            r"\u7531\u4e8e",
        ],
        "fix": [
            r"\btroubleshoot(?:ing)?\b",
            r"\bfix\b",
            r"\bsolve\b",
            r"\bsolution\b",
            r"\boptimi[sz]e\b",
            r"\badjust\b",
            r"\breduce\b",
            r"\blower\b",
            r"\bchange\b",
            r"\bdesalt\b",
            r"\u600e\u4e48\u529e",
            r"\u5982\u4f55\u89e3\u51b3",
            r"\u89e3\u51b3",
            r"\u6392\u67e5",
            r"\u5904\u7406",
            r"\u4f18\u5316",
            r"\u8c03\u6574",
        ],
        "parameter": [
            r"\bcondition\b",
            r"\bparameter\b",
            r"\bprotocol\b",
            r"\bvoltage\b",
            r"\bcurrent\b",
            r"\bbuffer\b",
            r"\bph\b",
            r"\bgel\b",
            r"\bconcentration\b",
            r"\btemperature\b",
            r"\u6761\u4ef6",
            r"\u53c2\u6570",
            r"\u914d\u65b9",
            r"\u7535\u538b",
            r"\u7535\u6d41",
            r"\u7f13\u51b2",
            r"\u6d53\u5ea6",
            r"\u6e29\u5ea6",
        ],
    }
    for layer, layer_patterns in patterns.items():
        for pattern in layer_patterns:
            if re.search(pattern, normalized, flags=re.I):
                scores[layer] += 0.35

    if method_question or buffer_recipe_question or table_question:
        scores["parameter"] += 0.5

    return {layer: min(1.0, round(score, 3)) for layer, score in scores.items()}


def query_profile(query: str) -> dict:
    text = normalize_retrieval_text(query)
    tokens = set(tokenize(query))
    figure_refs = figure_refs_in_text(text)
    table_refs = table_refs_in_text(text)
    buffer_refs = buffer_refs_in_text(text)
    buffer_recipe_question = bool(
        buffer_refs
        or re.search(
            r"\b(?:ingredients?|recipe|composition|component|components)\b|"
            r"\u914d\u65b9|\u6210\u5206",
            text,
            flags=re.I,
        )
        or (
            re.search(r"\b(?:buffer|ph)\b|\u7f13\u51b2", text, flags=re.I)
            and re.search(r"\b(?:mm|%|concentration|contains?|consist|consists)\b|\u542b|\u6d53\u5ea6", text, flags=re.I)
        )
    )
    unit_definition_question = bool(
        re.search(r"\b(?:unit|units|mobility|mobilities)\b|\u5355\u4f4d|\u8fc1\u79fb\u7387", text, flags=re.I)
    )
    figure_question = bool(figure_refs or re.search(r"\b(fig|figure)\b|\blane\s*\d*\b|图\s*\d*|泳道", text))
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
    query_layers = classify_query_layers(
        text,
        method_question=method_question,
        buffer_recipe_question=buffer_recipe_question,
        table_question=table_question,
    )
    query_topic_tags = classify_query_tags(text, QUERY_TOPIC_PATTERNS)
    query_intent_tags = classify_query_tags(text, QUERY_INTENT_PATTERNS)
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
        "buffer_recipe_question": buffer_recipe_question,
        "unit_definition_question": unit_definition_question,
        "buffer_refs": buffer_refs,
        "method_question": method_question,
        "metadata_question": metadata_question,
        "query_topic_tags": query_topic_tags,
        "query_intent_tags": query_intent_tags,
        "figure_refs": figure_refs,
        "table_refs": table_refs,
        "numbers": extract_numbers(text),
        "key_terms": key_terms,
        "query_layers": query_layers,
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


def buffer_refs_in_text(text: str) -> set[str]:
    refs = set()
    for match in re.finditer(r"\bbuffers?\s*#?\s*(\d+[a-z]?)\b", text, flags=re.I):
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


def anchor_refs_for_candidate(kind: str, text: str, metadata: dict) -> set[str]:
    refs: set[str] = set()
    kind = str(kind or "").lower()
    metadata = metadata or {}
    if kind == "figure":
        refs.update(figure_refs_in_text(str(text or "")))
        for field in ("figure_ref", "figure_number", "figure_id"):
            refs.update(anchor_ref_values(metadata.get(field)))
        refs.update(identifier_anchor_refs("figure", str(metadata.get("chunk_id") or "")))
        refs.update(identifier_anchor_refs("figure", str(metadata.get("derived_from_chunk_id") or "")))
    elif kind == "table":
        refs.update(table_refs_in_text(str(text or "")))
        for field in ("table_ref", "table_number", "table_id"):
            refs.update(anchor_ref_values(metadata.get(field)))
        refs.update(identifier_anchor_refs("table", str(metadata.get("chunk_id") or "")))
        refs.update(identifier_anchor_refs("table", str(metadata.get("derived_from_chunk_id") or "")))
    return {normalize_anchor_ref(ref) for ref in refs if normalize_anchor_ref(ref)}


def anchor_ref_values(value) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, (list, tuple, set)):
        values = value
    else:
        values = [value]
    refs: set[str] = set()
    for item in values:
        text = str(item or "").lower()
        refs.update(re.findall(r"\d+[a-z]?", text, flags=re.I))
    return refs


def identifier_anchor_refs(kind: str, identifier: str) -> set[str]:
    text = str(identifier or "").lower()
    if not text:
        return set()
    if kind == "table":
        patterns = [
            r"(?:^|[:/_-])pdf-table[:/_-](\d+[a-z]?)",
            r"(?:^|[:/_-])table[:/_-](\d+[a-z]?)",
            r"(?:^|[:/_-])table-row[:/_-](\d+[a-z]?)",
        ]
    else:
        patterns = [
            r"(?:^|[:/_-])figure-bundle[:/_-](\d+[a-z]?)",
            r"(?:^|[:/_-])figure[:/_-](\d+[a-z]?)",
            r"(?:^|[:/_-])fig[:/_-](\d+[a-z]?)",
        ]
    refs = set()
    for pattern in patterns:
        refs.update(match.group(1).lower() for match in re.finditer(pattern, text, flags=re.I))
    return refs


def normalize_anchor_ref(value: str) -> str:
    text = str(value or "").strip().lower()
    match = re.match(r"0*(\d+)([a-z]?)$", text)
    if not match:
        return text
    return f"{int(match.group(1))}{match.group(2)}"


def table_ref_matches(candidate: str, refs: set[str]) -> bool:
    candidate = normalize_anchor_ref(candidate)
    if not candidate:
        return False
    candidate_base = re.match(r"\d+", candidate)
    for ref in refs:
        ref = normalize_anchor_ref(ref)
        if candidate == ref:
            return True
        ref_base = re.match(r"\d+", ref)
        if candidate_base and ref_base and candidate_base.group(0) == ref_base.group(0):
            return True
    return False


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


PARAMETER_UNIT_RE = re.compile(
    r"(?<![a-z0-9])\d+(?:\.\d+)?\s*(?:"
    r"ma\s*/\s*cm\s*(?:2|\^2)?|v\s*/\s*cm|"
    r"degc|掳c|°c|"
    r"%|mm|cm|nm|kv|ma|v|kpa|min|sec|s|h|"
    r"mm|m|nm|渭m|碌m|µm|μm|"
    r"mmol|mol|mm|mM|M|nm|nM|"
    r"ug|渭g|碌g|µg|μg|mg|ml"
    r")(?=$|[^a-z0-9])",
    flags=re.I,
)


PARAMETER_CATEGORY_PATTERNS = {
    "dimension": r"\b(?:spacer|spacers|distance|thickness|thick|length|diameter|id|od|capillary|window|cm|mm|渭m|碌m|µm|μm)\b",
    "electrical": r"\b(?:voltage|volt|field|current|density|v/cm|ma/cm|kv|ma\b|\bv\b|electrode|electrodes)\b",
    "time": r"\b(?:time|duration|prerun|pre-run|minutes?|mins?|seconds?|hours?|\bmin\b|\bs\b|\bh\b)\b",
    "temperature": r"\b(?:temperature|temp|掳c|°c|degc|celsius)\b",
    "buffer": r"\b(?:buffer|tbe|tae|tris|glycine|acetate|mes|his|ph)\b",
    "concentration": r"\b(?:concentration|percent|%|mmol|mM|mol|nM|agarose|polyacrylamide|gel)\b",
    "injection": r"\b(?:injection|inject|pressure|hydrodynamic|sample|loaded|load)\b",
    "detection": r"\b(?:detection|detector|laser|wavelength|uv|lif|nm)\b",
}


def normalize_parameter_unit(value: str) -> str:
    normalized = str(value or "").lower()
    normalized = normalized.replace("µ", "u").replace("μ", "u").replace("渭", "u").replace("碌", "u")
    normalized = normalized.replace("掳", "°")
    normalized = re.sub(r"\s+", "", normalized)
    normalized = normalized.replace("sec", "s")
    normalized = normalized.replace("mins", "min").replace("minutes", "min")
    normalized = normalized.replace("°c", "c").replace("degc", "c")
    normalized = re.sub(r"cm(?:\^?2)$", "cm2", normalized)
    return normalized


def parameter_unit_expressions(text: str) -> set[str]:
    normalized = normalize_retrieval_text(text)
    return {normalize_parameter_unit(match.group(0)) for match in PARAMETER_UNIT_RE.finditer(normalized)}


def parameter_categories(text: str) -> set[str]:
    normalized = normalize_retrieval_text(text)
    return {
        category
        for category, pattern in PARAMETER_CATEGORY_PATTERNS.items()
        if re.search(pattern, normalized, flags=re.I)
    }


ENTITY_STOP_TERMS = {
    "according",
    "and",
    "answer",
    "assigned",
    "buffer",
    "capillary",
    "condition",
    "conditions",
    "density",
    "detection",
    "detector",
    "distance",
    "duration",
    "dna-fragment",
    "electrical",
    "electric",
    "electrode",
    "electrodes",
    "electrophoresis",
    "for",
    "field",
    "figure",
    "fragment",
    "fragments",
    "fresh",
    "gel",
    "injection",
    "laser",
    "method",
    "methods",
    "paper",
    "protocol",
    "question",
    "range",
    "result",
    "setup",
    "size",
    "study",
    "table",
    "temperature",
    "thickness",
    "time",
    "used",
    "voltage",
    "volume",
    "wavelength",
    "were",
    "the",
    "what",
    "which",
    "with",
    "dna",
}


CONFLICTING_ENTITY_GROUPS = [
    {"fluorescein", "eosin", "hpts"},
    {"afm", "pfge", "cze", "ce-lif", "sds-page", "page"},
    {"polyelectrolyte", "microparticle"},
]


CANONICAL_ENTITY_PATTERNS = {
    "polyelectrolyte": re.compile(
        r"\bpolyelectrolytes?\b|\bpoly\s*\(\s*styrenesul(?:ph|f)onates?\s*\)",
        flags=re.I,
    ),
    "microparticle": re.compile(
        r"\bmicroparticles?\b|\bmicrospheres?\b|\blatex(?:\s+(?:micro)?particles?|\s+microspheres?)?\b|"
        r"\bsub[-\s]*(?:micro(?:meter)?|u?m|µm|μm)(?:[-\s]*sized)?\s+particles?\b",
        flags=re.I,
    ),
    "tris-acetate": re.compile(r"\btris[-\s]?acetate\b", flags=re.I),
    "tris-glycine": re.compile(r"\btris[-\s]?glycine\b", flags=re.I),
}


def canonical_entity_hits(text: str) -> set[str]:
    normalized = normalize_retrieval_text(text)
    return {
        canonical
        for canonical, pattern in CANONICAL_ENTITY_PATTERNS.items()
        if pattern.search(normalized)
    }


def query_anchor_entities(query: str) -> set[str]:
    text = normalize_retrieval_text(query)
    entities = {
        token
        for token in tokenize(text)
        if len(token) >= 3 and token not in ENTITY_STOP_TERMS and not token.isdigit()
    }
    entities.update(canonical_entity_hits(text))
    for match in re.finditer(
        r"\b(?:ce-lif|sds-page|microfabricated|fluorescein|eosin|afm|pfge|cze|pgm1|factor\s+b|methods?\s+chapter|"
        r"tris[-\s]?acetate|tris[-\s]?glycine)\b",
        text,
        flags=re.I,
    ):
        entities.add(re.sub(r"\s+", " ", match.group(0).lower()).strip())
    return entities


def entity_alignment_score(query: str, text: str, metadata: dict) -> tuple[float, list[str]]:
    entities = query_anchor_entities(query)
    if not entities:
        return 0.0, []

    title_section = normalize_retrieval_text(
        " ".join(str(metadata.get(field, "")) for field in ("title", "section"))
    )
    combined = normalize_retrieval_text(f"{title_section} {text}")
    combined_tokens = set(tokenize(combined))
    title_canonical_hits = canonical_entity_hits(title_section)
    combined_canonical_hits = canonical_entity_hits(combined)
    reasons: list[str] = []
    bonus = 0.0

    normalized_entities = {entity.replace(" ", "-") for entity in entities} | entities
    normalized_entities.update(canonical_entity_hits(" ".join(normalized_entities)))
    title_hits = {
        entity
        for entity in normalized_entities
        if entity in title_section or entity.replace("-", " ") in title_section
    }
    title_hits.update(normalized_entities.intersection(title_canonical_hits))
    text_hits = {
        entity
        for entity in normalized_entities
        if entity in combined_tokens or entity in combined or entity.replace("-", " ") in combined
    }
    text_hits.update(normalized_entities.intersection(combined_canonical_hits))

    if title_hits:
        bonus += min(0.10, 0.045 + 0.02 * len(title_hits))
        reasons.append("entity_title_alignment")
    if len(text_hits) >= 2:
        bonus += min(0.05, 0.015 * len(text_hits))
        reasons.append("entity_text_alignment")

    for group in CONFLICTING_ENTITY_GROUPS:
        query_hits = group.intersection(normalized_entities)
        if not query_hits:
            continue
        other_hits = (group - query_hits).intersection(combined_canonical_hits)
        other_hits.update(
            entity
            for entity in group - query_hits
            if re.search(rf"\b{re.escape(entity)}\b", combined, flags=re.I)
        )
        missing_query_hits = query_hits - combined_canonical_hits
        missing_query_hits = {
            entity
            for entity in missing_query_hits
            if not re.search(rf"\b{re.escape(entity)}\b", combined, flags=re.I)
        }
        if other_hits and missing_query_hits:
            bonus -= 0.20
            reasons.append("entity_mismatch_penalty")
            break

    return bonus, reasons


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
    query_terms = profile["key_terms"]
    text_tokens = set(tokenize(text))
    role_terms = {"stacking", "resolving", "separating", "gel", "slab", "height", "thick", "thickness"}
    explicit_role_terms = {
        "stacking",
        "slab",
        "height",
        "thick",
        "thickness",
        "concentration",
    }
    role_overlap = role_terms.intersection(text_tokens)
    role_context = bool(explicit_role_terms.intersection(query_terms)) and len(role_overlap) >= 3

    query_units = parameter_unit_expressions(profile["raw"])
    text_units = parameter_unit_expressions(text_norm)
    shared_query_units = query_units.intersection(text_units)
    if len(query_units) >= 2 and len(shared_query_units) >= 2:
        coverage = len(shared_query_units) / len(query_units)
        bonus += min(0.09, 0.02 * len(shared_query_units) + (0.02 if coverage >= 0.75 else 0.0))
        reasons.append("method_parameter_query_unit_coverage")

    query_categories = parameter_categories(profile["raw"])
    text_categories = parameter_categories(text_norm)
    shared_categories = query_categories.intersection(text_categories)
    if len(query_categories) >= 2 and len(shared_categories) >= 2:
        bonus += min(0.07, 0.015 * len(shared_categories))
        reasons.append("method_parameter_category_coverage")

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

    dimension_hits = re.findall(r"\b\d+(?:\.\d+)?\s*(?:mm|cm)\b", text_norm, flags=re.I)
    if role_context and len({hit.replace(" ", "").lower() for hit in dimension_hits}) >= 2:
        bonus += 0.08
        reasons.append("method_parameter_dimension_set")

    percent_hits = re.findall(r"\b\d+(?:\.\d+)?\s*%", text_norm, flags=re.I)
    if role_context and len({hit.replace(" ", "").lower() for hit in percent_hits}) >= 2:
        bonus += 0.06
        reasons.append("method_parameter_gel_percent_set")

    has_complete_gel_geometry = (
        role_context
        and {"stacking", "resolving"}.issubset(text_tokens)
        and bool(re.search(r"\b(?:slab|thick|thickness)\b", text_norm, flags=re.I))
        and len({hit.replace(" ", "").lower() for hit in dimension_hits}) >= 2
        and len({hit.replace(" ", "").lower() for hit in percent_hits}) >= 2
    )
    if has_complete_gel_geometry:
        bonus += 0.10
        reasons.append("method_parameter_complete_gel_geometry")

    query_has_tris_pair = {"tris-acetate", "tris-glycine"}.issubset(query_terms)
    query_requests_ph_pair = bool(
        re.search(r"\bph\b|pH|缓冲|buffer", profile["raw"], flags=re.I)
        and re.search(r"compare|comparison|compared|different|versus|vs\.?|相比|不同|比较", profile["raw"], flags=re.I)
    )
    ph_value_hits = re.findall(r"\bph\s*\d+(?:\.\d+)?", text_norm, flags=re.I)
    has_ph_pair = len({hit.replace(" ", "").lower() for hit in ph_value_hits}) >= 2
    if (query_has_tris_pair or query_requests_ph_pair) and has_ph_pair:
        bonus += 0.12
        reasons.append("method_parameter_ph_pair")

    if (query_has_tris_pair or query_requests_ph_pair) and has_ph_pair and re.search(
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
