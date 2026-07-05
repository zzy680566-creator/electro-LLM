#!/usr/bin/env python3
"""
Filter RAG chunks by manual review results.

Expected workflow:
1. Review literature_records.csv and add a refined_recommendation column.
2. Mark approved records as A-建议入库.
3. Run this script to keep only matching record_id chunks.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable


DEFAULT_REVIEW_VALUE = "A-建议入库"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Keep only RAG chunks whose literature record is approved in the reviewed CSV."
    )
    parser.add_argument(
        "--reviewed-csv",
        default="data/raw/literature_records.csv",
        help="Reviewed literature CSV with record_id and refined_recommendation columns.",
    )
    parser.add_argument(
        "--chunks",
        default="data/raw/rag_chunks.jsonl",
        help="Original RAG chunks JSONL file.",
    )
    parser.add_argument(
        "--out",
        default="data/processed/approved_rag_chunks.jsonl",
        help="Output JSONL path for approved chunks.",
    )
    parser.add_argument(
        "--recommendation-column",
        default="refined_recommendation",
        help="CSV column containing manual review recommendation.",
    )
    parser.add_argument(
        "--approved-value",
        default=DEFAULT_REVIEW_VALUE,
        help="Recommendation value treated as approved.",
    )
    args = parser.parse_args()

    reviewed_csv = Path(args.reviewed_csv)
    chunks_path = Path(args.chunks)
    out_path = Path(args.out)

    approved_ids = load_approved_record_ids(
        reviewed_csv,
        recommendation_column=args.recommendation_column,
        approved_value=args.approved_value,
    )
    total_chunks, kept_chunks = filter_chunks(chunks_path, out_path, approved_ids)

    print(f"Approved records: {len(approved_ids)}")
    print(f"Input chunks: {total_chunks}")
    print(f"Approved chunks written: {kept_chunks}")
    print(f"Wrote {out_path}")


def load_approved_record_ids(
    csv_path: Path,
    recommendation_column: str,
    approved_value: str,
) -> set[str]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Reviewed CSV not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ValueError(f"Reviewed CSV has no header row: {csv_path}")

        required_columns = {"record_id", recommendation_column}
        missing = required_columns.difference(reader.fieldnames)
        if missing:
            columns = ", ".join(reader.fieldnames)
            raise ValueError(f"Missing required column(s): {', '.join(sorted(missing))}. Found: {columns}")

        approved_ids = set()
        for row in reader:
            recommendation = normalize_cell(row.get(recommendation_column, ""))
            record_id = normalize_cell(row.get("record_id", ""))
            if record_id and recommendation == approved_value:
                approved_ids.add(record_id)
        return approved_ids


def filter_chunks(chunks_path: Path, out_path: Path, approved_ids: set[str]) -> tuple[int, int]:
    if not chunks_path.exists():
        raise FileNotFoundError(f"RAG chunks file not found: {chunks_path}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    kept = 0
    with chunks_path.open("r", encoding="utf-8") as source, out_path.open(
        "w", encoding="utf-8", newline="\n"
    ) as target:
        for item in read_jsonl(source):
            total += 1
            if normalize_cell(item.get("record_id", "")) in approved_ids:
                target.write(json.dumps(item, ensure_ascii=False) + "\n")
                kept += 1
    return total, kept


def read_jsonl(lines: Iterable[str]) -> Iterable[dict]:
    for line_number, line in enumerate(lines, start=1):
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


def normalize_cell(value: object) -> str:
    return str(value or "").strip()


if __name__ == "__main__":
    main()
