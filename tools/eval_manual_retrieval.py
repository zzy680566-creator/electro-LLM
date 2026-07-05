#!/usr/bin/env python3
"""Evaluate manual retrieval quality against a JSONL question set."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path

from vector_store import cosine_similarity, create_embedder, lexical_overlap, load_store_info, tokenize


DEFAULT_DB = "data/vector/instrument_manuals_fused_bge.sqlite3"
DEFAULT_QUESTIONS = "data/eval/manual_retrieval_questions.jsonl"


@dataclass
class Result:
    question: str
    expected_section: str
    top_sections: list[str]
    top_chunk_ids: list[str]
    top_scores: list[float]
    top1_section_hit: bool
    top3_section_hit: bool
    top5_section_hit: bool
    top1_keyword_hit: bool
    top3_keyword_hit: bool
    top5_keyword_hit: bool


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval against instrument manual questions.")
    parser.add_argument("--db", default=DEFAULT_DB, help="SQLite vector database path.")
    parser.add_argument("--questions", default=DEFAULT_QUESTIONS, help="Questions JSONL path.")
    parser.add_argument("--provider", default="local-bge-m3", choices=["hash", "openai-compatible", "local-bge-m3"])
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--out", default="data/eval/manual_retrieval_results.jsonl", help="Detailed results JSONL.")
    parser.add_argument("--misses", type=int, default=12, help="Number of misses to print.")
    args = parser.parse_args()

    questions = read_jsonl(Path(args.questions))
    rows, info = load_chunks(Path(args.db))
    embedder = create_embedder(args.provider, dimensions=int(info.get("dimensions") or 384))

    results = []
    for item in questions:
        results.append(evaluate_one(item, rows, embedder, args.top_k))

    write_results(Path(args.out), results)
    print_summary(results, args)


def evaluate_one(item: dict, rows: list[dict], embedder, top_k: int) -> Result:
    question = str(item["question"])
    expected_section = normalize(str(item["expected_section"]))
    expected_keywords = [normalize(str(keyword)) for keyword in item.get("expected_keywords", [])]
    query_vector = embedder.embed([question])[0]
    query_tokens = set(tokenize(question))

    scored = []
    for row in rows:
        vector_score = cosine_similarity(query_vector, row["embedding"])
        keyword_score = lexical_overlap(query_tokens, row["text"])
        score = 0.3 * vector_score + 0.7 * keyword_score
        scored.append((score, row))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    top = scored[:top_k]

    sections = [normalize(str(pair[1]["metadata"].get("section", ""))) for pair in top]
    paths = [normalize(" > ".join(pair[1]["metadata"].get("section_path", []))) for pair in top]
    texts = [normalize(pair[1]["text"]) for pair in top]
    chunk_ids = [pair[1]["chunk_id"] for pair in top]
    scores = [round(pair[0], 6) for pair in top]

    def section_hit(limit: int) -> bool:
        return any(expected_section in sections[i] or expected_section in paths[i] for i in range(min(limit, len(top))))

    def keyword_hit(limit: int) -> bool:
        if not expected_keywords:
            return False
        for i in range(min(limit, len(top))):
            haystack = texts[i] + " " + sections[i] + " " + paths[i]
            if any(keyword and keyword in haystack for keyword in expected_keywords):
                return True
        return False

    return Result(
        question=question,
        expected_section=str(item["expected_section"]),
        top_sections=[pair[1]["metadata"].get("section", "") for pair in top],
        top_chunk_ids=chunk_ids,
        top_scores=scores,
        top1_section_hit=section_hit(1),
        top3_section_hit=section_hit(3),
        top5_section_hit=section_hit(5),
        top1_keyword_hit=keyword_hit(1),
        top3_keyword_hit=keyword_hit(3),
        top5_keyword_hit=keyword_hit(5),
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
            rows.append(
                {
                    "chunk_id": row["chunk_id"],
                    "title": row["title"],
                    "text": row["text"],
                    "metadata": json.loads(row["metadata_json"] or "{}"),
                    "embedding": json.loads(row["embedding"]),
                }
            )
        return rows, info
    finally:
        conn.close()


def read_jsonl(path: Path) -> list[dict]:
    items = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {error}") from error
    return items


def write_results(path: Path, results: list[Result]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result.__dict__, ensure_ascii=False) + "\n")


def print_summary(results: list[Result], args: argparse.Namespace) -> None:
    total = len(results)
    metrics = {
        "section_top1": sum(r.top1_section_hit for r in results),
        "section_top3": sum(r.top3_section_hit for r in results),
        "section_top5": sum(r.top5_section_hit for r in results),
        "keyword_top1": sum(r.top1_keyword_hit for r in results),
        "keyword_top3": sum(r.top3_keyword_hit for r in results),
        "keyword_top5": sum(r.top5_keyword_hit for r in results),
    }
    print(f"Questions: {total}")
    print(f"DB: {args.db}")
    print(f"Results: {args.out}")
    for name, count in metrics.items():
        print(f"{name}: {count}/{total} = {count / total:.1%}")

    misses = [r for r in results if not r.top3_section_hit]
    if misses:
        print(f"\nTop3 section misses (showing {min(args.misses, len(misses))}/{len(misses)}):")
        for result in misses[: args.misses]:
            print(f"- Q: {result.question}")
            print(f"  expected: {result.expected_section}")
            print(f"  got: {result.top_sections[:3]}")
            print(f"  chunks: {result.top_chunk_ids[:3]}")


def normalize(text: str) -> str:
    return "".join(text.lower().split())


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        raise
