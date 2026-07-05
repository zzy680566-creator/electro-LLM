#!/usr/bin/env python3
"""Repair full-text RAG chunk metadata and evidence shape.

This is a light-touch post processor for already converted Markdown chunks. It
does not invent content. It fixes common conversion artifacts:
- table continuation chunks misclassified as body;
- image-only figure chunks that should be penalized by rerankers;
- figure/table captions hidden in non-visual chunks;
- table continuation chunks missing their table caption context.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable


DEFAULT_IN = "data/processed/fulltext_rag_chunks_10pdf_test.jsonl"
DEFAULT_OUT = "data/processed/fulltext_rag_chunks_10pdf_optimized.jsonl"
DEFAULT_TABLES_DIR = "data/fulltext/tables"


def main() -> None:
    parser = argparse.ArgumentParser(description="Repair converted full-text RAG chunks.")
    parser.add_argument("--chunks", default=DEFAULT_IN, help="Input JSONL chunks.")
    parser.add_argument("--out", default=DEFAULT_OUT, help="Output repaired JSONL chunks.")
    parser.add_argument(
        "--tables-dir",
        default="",
        help="Optional directory of structured table JSON files from extract_pdf_tables.py.",
    )
    args = parser.parse_args()

    rows = list(read_jsonl(Path(args.chunks)))
    tables_by_record = load_structured_tables(Path(args.tables_dir)) if args.tables_dir else {}
    repaired = repair_chunks(rows, tables_by_record=tables_by_record)
    write_jsonl(Path(args.out), repaired)
    print(json.dumps(summarize(rows, repaired, args.out), ensure_ascii=False, indent=2))


def repair_chunks(rows: list[dict], tables_by_record: dict[str, list[dict]] | None = None) -> list[dict]:
    tables_by_record = tables_by_record or {}
    by_record: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_record[str(row.get("record_id", ""))].append(row)

    repaired: list[dict] = []
    for record_rows in by_record.values():
        record_repaired: list[dict] = []
        current_table_caption = ""
        current_table_heading = ""
        current_table_header: list[str] = []
        for row in record_rows:
            item = json.loads(json.dumps(row, ensure_ascii=False))
            metadata = item.setdefault("metadata", {})
            text = str(item.get("text", ""))
            chunk_type = str(metadata.get("chunk_type", ""))
            visual_refs = metadata.setdefault("visual_refs", {})

            if chunk_type == "abbreviations" and has_method_parameter_signal(text):
                chunk_type = "body"

            captions = extract_captions(text)
            if captions["figure_captions"]:
                visual_refs["figure_captions"] = merge_unique(
                    visual_refs.get("figure_captions") or [],
                    captions["figure_captions"],
                )
                if chunk_type in {"body", "results", "methods"}:
                    chunk_type = "figure_context"

            if captions["table_captions"]:
                visual_refs["table_captions"] = merge_unique(
                    visual_refs.get("table_captions") or [],
                    captions["table_captions"],
                )
                current_table_caption = captions["table_captions"][-1]
                current_table_heading = str(metadata.get("section", ""))
                chunk_type = "table"

            if is_table_continuation(text):
                chunk_type = "table"
                header = extract_table_header(text)
                if header:
                    current_table_header = header
                if current_table_caption:
                    metadata["table_context"] = {
                        "caption": current_table_caption,
                        "section": current_table_heading,
                        "header": current_table_header,
                    }
                    if current_table_caption not in text:
                        item["text"] = f"{current_table_caption}\n{text}"

            quality = metadata.setdefault("text_quality", {})
            quality["visual_only"] = is_visual_only(text, metadata)
            quality["tabular_text"] = is_table_continuation(str(item.get("text", ""))) or chunk_type == "table"
            quality["meaningful_chars"] = meaningful_char_count(text)

            metadata["chunk_type"] = chunk_type
            record_repaired.append(item)
        repaired.extend(record_repaired)
        repaired.extend(build_evidence_chunks(record_repaired))
        record_id = str(record_repaired[0].get("record_id", "")) if record_repaired else ""
        if record_id in tables_by_record:
            repaired.extend(structured_table_evidence_chunks(record_repaired, tables_by_record[record_id]))
    return repaired


def load_structured_tables(tables_dir: Path) -> dict[str, list[dict]]:
    if not tables_dir.exists():
        raise FileNotFoundError(f"Structured tables directory not found: {tables_dir}")
    by_record: dict[str, list[dict]] = defaultdict(list)
    for path in sorted(tables_dir.glob("*.json")):
        if path.name.startswith("_"):
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        doi = str(payload.get("doi") or "").strip().lower()
        if not doi:
            continue
        by_record[doi].extend(payload.get("tables") or [])
    return by_record


def build_evidence_chunks(rows: list[dict]) -> list[dict]:
    evidence_chunks: list[dict] = []
    counters: dict[str, int] = defaultdict(int)
    for row in rows:
        for chunk in table_row_evidence_chunks(row):
            counters["table_row"] += 1
            chunk["chunk_id"] = f"{row.get('chunk_id')}:table-row:{counters['table_row']:03d}"
            evidence_chunks.append(chunk)
        for chunk in figure_evidence_chunks(row):
            counters["figure"] += 1
            chunk["chunk_id"] = f"{row.get('chunk_id')}:figure:{counters['figure']:03d}"
            evidence_chunks.append(chunk)
        for chunk in method_evidence_chunks(row):
            counters["method"] += 1
            chunk["chunk_id"] = f"{row.get('chunk_id')}:method:{counters['method']:03d}"
            evidence_chunks.append(chunk)
    for chunk in figure_bundle_evidence_chunks(rows):
        counters["figure_bundle"] += 1
        chunk["chunk_id"] = f"{rows[0].get('record_id', '')}:figure-bundle:{counters['figure_bundle']:03d}"
        evidence_chunks.append(chunk)
    return evidence_chunks


def structured_table_evidence_chunks(rows: list[dict], tables: list[dict]) -> list[dict]:
    if not rows or not tables:
        return []

    prototype = rows[0]
    title = str(prototype.get("title", ""))
    record_id = str(prototype.get("record_id", ""))
    common_metadata = prototype.get("metadata", {})
    chunks = []
    for table_index, table in enumerate(tables, start=1):
        columns = [str(column or "").strip() for column in table.get("columns") or []]
        rows_data = table.get("rows") or []
        caption = str(table.get("caption") or "").strip()
        table_number = str(table.get("table_number") or table_index)
        table_id = str(table.get("table_id") or f"{record_id}:pdf-table:{table_number}")
        page = table.get("page")

        full_text = structured_table_full_text(caption, columns, rows_data, page)
        if full_text:
            chunks.append(
                structured_table_chunk(
                    prototype=prototype,
                    chunk_id=f"{record_id}:pdf-table:{table_number}:full",
                    text=full_text,
                    chunk_type="pdf_table_full_evidence",
                    evidence_kind="pdf_table_full",
                    table=table,
                    columns=columns,
                    title=title,
                    common_metadata=common_metadata,
                )
            )

        for row_index, row in enumerate(rows_data, start=1):
            values = row_to_values(row, columns)
            row_text = structured_table_row_text(caption, columns, values, page, row_index)
            if not row_text:
                continue
            chunks.append(
                structured_table_chunk(
                    prototype=prototype,
                    chunk_id=f"{record_id}:pdf-table:{table_number}:row:{row_index:03d}",
                    text=row_text,
                    chunk_type="pdf_table_row_evidence",
                    evidence_kind="pdf_table_row",
                    table=table,
                    columns=columns,
                    title=title,
                    common_metadata=common_metadata,
                    row_index=row_index,
                    row_values=values,
                )
            )
        for extreme in structured_table_extreme_texts(caption, columns, rows_data, page):
            chunks.append(
                structured_table_chunk(
                    prototype=prototype,
                    chunk_id=f"{record_id}:pdf-table:{table_number}:extreme:{extreme['column_key']}:{extreme['kind']}",
                    text=extreme["text"],
                    chunk_type="pdf_table_extreme_evidence",
                    evidence_kind="pdf_table_extreme",
                    table=table,
                    columns=columns,
                    title=title,
                    common_metadata=common_metadata,
                    row_index=extreme["row_index"],
                    row_values=extreme["row_values"],
                    extra_metadata={
                        "extreme_kind": extreme["kind"],
                        "extreme_column": extreme["column"],
                        "extreme_value": extreme["value"],
                    },
                )
            )
    return chunks


def structured_table_chunk(
    prototype: dict,
    chunk_id: str,
    text: str,
    chunk_type: str,
    evidence_kind: str,
    table: dict,
    columns: list[str],
    title: str,
    common_metadata: dict,
    row_index: int | None = None,
    row_values: dict | None = None,
    extra_metadata: dict | None = None,
) -> dict:
    metadata = json.loads(json.dumps(common_metadata, ensure_ascii=False))
    metadata.update(
        {
            "chunk_type": chunk_type,
            "evidence_kind": evidence_kind,
            "parser": "pdfplumber",
            "doi": str(metadata.get("doi") or prototype.get("record_id") or ""),
            "section": str(table.get("caption") or metadata.get("section") or ""),
            "table_id": table.get("table_id", ""),
            "table_number": table.get("table_number", ""),
            "table_caption": table.get("caption", ""),
            "table_page": table.get("page"),
            "table_columns": columns,
        }
    )
    if row_index is not None:
        metadata["table_row_index"] = row_index
    if row_values is not None:
        metadata["table_row_values"] = row_values
    if extra_metadata:
        metadata.update(extra_metadata)
    metadata.setdefault("text_quality", {})
    metadata["text_quality"]["derived_evidence"] = True
    metadata["text_quality"]["structured_pdf_table"] = True
    return {
        "chunk_id": chunk_id,
        "record_id": prototype.get("record_id", ""),
        "source": f"{prototype.get('source', 'fulltext')}_pdf_table",
        "title": title,
        "text": text,
        "metadata": metadata,
    }


def structured_table_full_text(caption: str, columns: list[str], rows_data: list, page) -> str:
    if not rows_data or not columns:
        return ""
    lines = []
    if page:
        lines.append(f"Page: {page}")
    if caption:
        lines.append(caption)
    lines.append("Columns: " + " | ".join(columns))
    for index, row in enumerate(rows_data, start=1):
        values = row_to_values(row, columns)
        rendered = "; ".join(f"{key}: {value}" for key, value in values.items() if value)
        if rendered:
            lines.append(f"Row {index}: {rendered}")
    return "\n".join(lines).strip()


def structured_table_row_text(caption: str, columns: list[str], values: dict[str, str], page, row_index: int) -> str:
    if not values:
        return ""
    parts = []
    if page:
        parts.append(f"Page: {page}")
    if caption:
        parts.append(caption)
    parts.append("Columns: " + " | ".join(columns))
    parts.append(f"Row {row_index}: " + "; ".join(f"{key}: {value}" for key, value in values.items() if value))
    return "\n".join(part for part in parts if part).strip()


def structured_table_extreme_texts(caption: str, columns: list[str], rows_data: list, page) -> list[dict]:
    if len(rows_data or []) < 2 or not columns:
        return []
    values_by_row = [(index, row_to_values(row, columns)) for index, row in enumerate(rows_data, start=1)]
    chunks = []
    for column in columns:
        if is_identifier_column(column):
            continue
        numeric_values = []
        for row_index, values in values_by_row:
            value = parse_table_number(values.get(column, ""))
            if value is not None:
                numeric_values.append((value, row_index, values))
        if len(numeric_values) < 2:
            continue
        for kind, selected in [("max", max(numeric_values, key=lambda item: item[0])), ("min", min(numeric_values, key=lambda item: item[0]))]:
            value, row_index, row_values = selected
            rendered_row = "; ".join(f"{key}: {val}" for key, val in row_values.items() if val)
            direction = "maximum/highest/largest/最大/最高" if kind == "max" else "minimum/lowest/smallest/最小/最低"
            column_hint = table_column_hint(column)
            lines = []
            if page:
                lines.append(f"Page: {page}")
            if caption:
                lines.append(caption)
            lines.append(f"Structured table {direction} evidence for column {column}{column_hint}.")
            lines.append(f"The {kind} value in column {column} is {row_values.get(column, value)} at row {row_index}.")
            lines.append(f"Row {row_index}: {rendered_row}")
            chunks.append(
                {
                    "kind": kind,
                    "column": column,
                    "column_key": safe_chunk_key(column),
                    "value": row_values.get(column, str(value)),
                    "row_index": row_index,
                    "row_values": row_values,
                    "text": "\n".join(lines).strip(),
                }
            )
    return chunks


def parse_table_number(value: str) -> float | None:
    text = str(value or "").replace(",", "").replace("−", "-")
    match = re.match(r"^\s*-?\d+(?:\.\d+)?", text)
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def table_column_hint(column: str) -> str:
    lowered = column.lower()
    hints = []
    if "band" in lowered and "%" in column:
        hints.append("band percentage")
    if "r'e" in lowered or "stokes" in lowered:
        hints.append("apparent electrophoretical Stokes radius")
    if "pka" in lowered:
        hints.append("pKa")
    return f" ({'; '.join(hints)})" if hints else ""


def is_identifier_column(column: str) -> bool:
    key = re.sub(r"[^a-z0-9]+", "", str(column).lower())
    return key in {"no", "number", "bandno", "bandnumber", "row"}


def safe_chunk_key(value: str) -> str:
    key = re.sub(r"[^a-zA-Z0-9]+", "-", str(value).strip().lower()).strip("-")
    return key or "column"


def row_to_values(row: object, columns: list[str]) -> dict[str, str]:
    if isinstance(row, dict):
        return {str(key): str(value or "").strip() for key, value in row.items()}
    values = [str(value or "").strip() for value in (row or [])]
    if len(values) < len(columns):
        values += [""] * (len(columns) - len(values))
    return {columns[index] if index < len(columns) else f"column_{index + 1}": value for index, value in enumerate(values)}


def base_evidence_chunk(source: dict, text: str, chunk_type: str, evidence_kind: str) -> dict:
    metadata = json.loads(json.dumps(source.get("metadata", {}), ensure_ascii=False))
    metadata["chunk_type"] = chunk_type
    metadata["evidence_kind"] = evidence_kind
    metadata["derived_from_chunk_id"] = source.get("chunk_id", "")
    metadata.setdefault("text_quality", {})
    metadata["text_quality"]["derived_evidence"] = True
    return {
        "chunk_id": "",
        "record_id": source.get("record_id", ""),
        "source": f"{source.get('source', 'fulltext')}_evidence",
        "title": source.get("title", ""),
        "text": text,
        "metadata": metadata,
    }


def table_row_evidence_chunks(row: dict) -> list[dict]:
    metadata = row.get("metadata", {})
    if metadata.get("chunk_type") != "table" and not metadata.get("text_quality", {}).get("tabular_text"):
        return []

    text = str(row.get("text", ""))
    table_rows = extract_table_rows(text)
    if not table_rows:
        return []

    context = metadata.get("table_context") or {}
    caption = str(context.get("caption") or first_caption(metadata, "table") or "").strip()
    header = context.get("header") or extract_table_header(text)
    section = str(metadata.get("section", "")).strip()
    chunks = []
    for index, data_row in enumerate(table_rows, start=1):
        row_text = "\n".join(
            part
            for part in [
                f"Section: {section}" if section else "",
                caption,
                "\n".join(header) if header else "",
                data_row,
            ]
            if part
        )
        chunk = base_evidence_chunk(row, row_text, "table_row_evidence", "table_row")
        chunk["metadata"]["table_row_index"] = index
        chunk["metadata"]["table_caption"] = caption
        chunk["metadata"]["table_header"] = header
        chunks.append(chunk)
    for index, transposed in enumerate(transposed_table_evidence_texts(text, caption, header, section), start=1):
        chunk = base_evidence_chunk(row, transposed["text"], "table_column_evidence", "table_column")
        chunk["metadata"]["table_column_index"] = index
        chunk["metadata"]["table_caption"] = caption
        chunk["metadata"]["table_header"] = header
        chunk["metadata"]["table_column_label"] = transposed["column_label"]
        chunk["metadata"]["table_column_values"] = transposed["values"]
        chunks.append(chunk)
    return chunks


def figure_evidence_chunks(row: dict) -> list[dict]:
    metadata = row.get("metadata", {})
    visual_refs = metadata.get("visual_refs") or {}
    captions = visual_refs.get("figure_captions") or extract_captions(str(row.get("text", "")))["figure_captions"]
    explanatory_spans = figure_explanatory_spans(str(row.get("text", "")))
    if not captions and not explanatory_spans:
        return []

    image_links = visual_refs.get("image_links") or markdown_image_links(str(row.get("text", "")))
    assets = metadata.get("assets") or []
    asset_paths = [str(asset.get("path", "")) for asset in assets if asset.get("path")]
    body = evidence_body_without_long_tables(str(row.get("text", "")))
    chunks = []
    for index, caption in enumerate(captions, start=1):
        text = "\n".join(
            part
            for part in [
                f"Section: {metadata.get('section', '')}".strip(),
                "Images: " + ", ".join(image_links) if image_links else "",
                "Assets: " + ", ".join(asset_paths) if asset_paths else "",
                caption,
                body if caption not in body else "",
            ]
            if part
        )
        chunk = base_evidence_chunk(row, text, "figure_evidence", "figure_caption")
        chunk["metadata"]["figure_caption_index"] = index
        chunk["metadata"]["figure_caption"] = caption
        chunks.append(chunk)
    for index, span in enumerate(explanatory_spans, start=1):
        if any(span in chunk["text"] for chunk in chunks):
            continue
        text = "\n".join(
            part
            for part in [
                f"Section: {metadata.get('section', '')}".strip(),
                "Images: " + ", ".join(image_links) if image_links else "",
                "Assets: " + ", ".join(asset_paths) if asset_paths else "",
                span,
            ]
            if part
        )
        chunk = base_evidence_chunk(row, text, "figure_evidence", "figure_explanation")
        chunk["metadata"]["figure_explanation_index"] = index
        chunks.append(chunk)
    return chunks


def figure_bundle_evidence_chunks(rows: list[dict]) -> list[dict]:
    bundles: dict[str, dict] = {}
    prototypes: dict[str, dict] = {}
    for row in rows:
        text = str(row.get("text", ""))
        metadata = row.get("metadata", {})
        captions = (metadata.get("visual_refs") or {}).get("figure_captions") or extract_captions(text)["figure_captions"]
        for caption in captions:
            ref = first_figure_ref(caption)
            if not ref:
                continue
            bundle = bundles.setdefault(ref, {"captions": [], "mentions": [], "images": [], "assets": [], "sections": []})
            prototypes.setdefault(ref, row)
            bundle["captions"] = merge_unique(bundle["captions"], [caption])
            bundle["sections"] = merge_unique(bundle["sections"], [str(metadata.get("section", ""))] if metadata.get("section") else [])
            bundle["images"] = merge_unique(bundle["images"], markdown_image_links(text))
            assets = metadata.get("assets") or []
            bundle["assets"] = merge_unique(bundle["assets"], [str(asset.get("path", "")) for asset in assets if asset.get("path")])
        for span in figure_explanatory_spans(text):
            refs = figure_refs_in_text(span)
            for ref in refs:
                bundle = bundles.setdefault(ref, {"captions": [], "mentions": [], "images": [], "assets": [], "sections": []})
                prototypes.setdefault(ref, row)
                bundle["mentions"] = merge_unique(bundle["mentions"], [span])
                if metadata.get("section"):
                    bundle["sections"] = merge_unique(bundle["sections"], [str(metadata.get("section", ""))])

    chunks = []
    for ref, bundle in sorted(bundles.items(), key=lambda item: figure_ref_sort_key(item[0])):
        if not bundle["captions"] and not bundle["mentions"]:
            continue
        prototype = prototypes.get(ref) or rows[0]
        parts = [
            f"Figure bundle: Figure {ref}",
            "Sections: " + " | ".join(bundle["sections"]) if bundle["sections"] else "",
            "Images: " + ", ".join(bundle["images"]) if bundle["images"] else "",
            "Assets: " + ", ".join(bundle["assets"]) if bundle["assets"] else "",
            "Captions:",
            "\n".join(f"- {caption}" for caption in bundle["captions"]) if bundle["captions"] else "",
            "Text mentions:",
            "\n".join(f"- {mention}" for mention in bundle["mentions"][:6]) if bundle["mentions"] else "",
        ]
        text = "\n".join(part for part in parts if part).strip()
        if len(text) > 2200:
            text = text[:2200].rstrip()
        chunk = base_evidence_chunk(prototype, text, "figure_bundle_evidence", "figure_bundle")
        chunk["metadata"]["figure_ref"] = ref
        chunk["metadata"]["figure_captions"] = bundle["captions"]
        chunk["metadata"]["figure_mentions"] = bundle["mentions"]
        chunks.append(chunk)
    return chunks


def method_evidence_chunks(row: dict) -> list[dict]:
    metadata = row.get("metadata", {})
    text = str(row.get("text", ""))
    spans = method_parameter_spans(text)
    if not spans:
        return []

    chunks = []
    section = str(metadata.get("section", "")).strip()
    for index, span in enumerate(spans, start=1):
        evidence_text = "\n".join(part for part in [f"Section: {section}" if section else "", span] if part)
        chunk = base_evidence_chunk(row, evidence_text, "method_evidence", "method_parameters")
        chunk["metadata"]["method_evidence_index"] = index
        chunks.append(chunk)
    return chunks


def extract_captions(text: str) -> dict[str, list[str]]:
    refs = {"figure_captions": [], "table_captions": []}
    compact_lines = [line.strip() for line in str(text or "").splitlines() if line.strip()]
    joined = " ".join(compact_lines)

    for line in compact_lines:
        cleaned = re.sub(r"^[#>*\s]+", "", line).strip()
        cleaned = re.sub(r"[*_`]+", "", cleaned).strip()
        if re.match(r"(?i)^(?:fig\.?|figure)\s*\d+[a-z]?\s*[:.\s-]", cleaned):
            refs["figure_captions"].append(clean_caption(cleaned))
        elif re.match(r"(?i)^table\s*\d+[a-z]?\s*[:.\s-]", cleaned):
            refs["table_captions"].append(clean_caption(cleaned))

    for pattern, key in [
        (r"(?is)\*\*(?:fig\.?|figure)\s*\d+[a-z]?\*\*\s*[:.\s-]+.{20,500}", "figure_captions"),
        (r"(?is)\*\*table\s*\d+[a-z]?\*\*\s*[:.\s-]+.{20,500}", "table_captions"),
    ]:
        for match in re.finditer(pattern, joined):
            caption = re.sub(r"[*_`]+", "", match.group(0))
            caption = re.sub(r"\s+", " ", caption).strip()
            refs[key].append(clean_caption(caption))
    return {key: merge_unique([], value) for key, value in refs.items()}


def clean_caption(caption: str) -> str:
    caption = re.sub(r"\s+", " ", str(caption or "")).strip()
    caption = re.split(r"\s+\|\s*(?:No\.?|[-]{2,}|\d+)\s*\|", caption, maxsplit=1, flags=re.I)[0].strip()
    caption = re.split(r"\s+\|\s*\|\s*", caption, maxsplit=1)[0].strip()
    return caption[:700].rstrip()


def is_table_continuation(text: str) -> bool:
    lines = [line.strip() for line in str(text or "").splitlines() if line.strip()]
    if not lines:
        return False
    pipe_lines = [line for line in lines if line.count("|") >= 2]
    if len(pipe_lines) >= 2:
        return True
    pipe_chars = sum(line.count("|") for line in lines)
    return lines[0].startswith("|") and pipe_chars >= 4


def extract_table_header(text: str) -> list[str]:
    inline_header = extract_inline_table_header(text)
    if inline_header:
        return [inline_header]
    lines = [line.strip() for line in str(text or "").splitlines() if line.strip()]
    for index in range(len(lines) - 1):
        if lines[index].count("|") < 2:
            continue
        if is_markdown_separator(lines[index + 1]):
            return [lines[index], lines[index + 1]]
    return []


def extract_table_rows(text: str) -> list[str]:
    inline_rows = extract_inline_numbered_table_rows(text)
    if inline_rows:
        return inline_rows

    rows = []
    for line in str(text or "").splitlines():
        cleaned = line.strip()
        if cleaned.count("|") < 2:
            continue
        if is_markdown_separator(cleaned):
            continue
        if looks_like_empty_table_row(cleaned):
            continue
        rows.append(cleaned)
    header = extract_table_header(text)
    if header:
        header_line = header[0]
        rows = [row for row in rows if row != header_line]
    return rows


def transposed_table_evidence_texts(text: str, caption: str, header: list[str], section: str) -> list[dict]:
    table = parse_markdown_table(text)
    if not table:
        return []
    headers, rows = table
    if len(headers) < 5 or len(rows) < 2:
        return []

    descriptor_count = infer_descriptor_column_count(headers, rows)
    if descriptor_count <= 0 or descriptor_count >= len(headers) - 1:
        return []

    chunks = []
    for col_index in range(descriptor_count, len(headers)):
        column_label = clean_table_cell(headers[col_index])
        if not column_label:
            continue
        values = {}
        for row_cells in rows:
            if len(row_cells) <= col_index:
                continue
            descriptor = transposed_descriptor(row_cells[:descriptor_count])
            value = clean_table_cell(row_cells[col_index])
            if descriptor and value:
                values[descriptor] = value
        if len(values) < 2:
            continue
        rendered_values = "; ".join(f"{key}: {value}" for key, value in values.items())
        parts = [
            f"Section: {section}" if section else "",
            caption,
            "Transposed Markdown table evidence. Read this as one column entity with all row attributes.",
            "Original header: " + " | ".join(headers),
            f"Column entity: {column_label}",
            f"Values: {rendered_values}",
        ]
        chunks.append({"column_label": column_label, "values": values, "text": "\n".join(part for part in parts if part)})
    return chunks


def parse_markdown_table(text: str) -> tuple[list[str], list[list[str]]] | None:
    lines = [line.strip() for line in str(text or "").splitlines() if line.strip()]
    for index in range(len(lines) - 1):
        if lines[index].count("|") < 2 or not is_markdown_separator(lines[index + 1]):
            continue
        headers = markdown_cells(lines[index])
        rows = []
        for line in lines[index + 2 :]:
            if line.count("|") < 2:
                if rows:
                    break
                continue
            if is_markdown_separator(line):
                continue
            cells = markdown_cells(line)
            if len(cells) < 2 or looks_like_empty_table_cells(cells):
                continue
            if len(cells) < len(headers):
                cells += [""] * (len(headers) - len(cells))
            rows.append(cells[: len(headers)])
        if headers and rows:
            return headers, rows
    return None


def markdown_cells(line: str) -> list[str]:
    return [clean_table_cell(cell) for cell in str(line).strip().strip("|").split("|")]


def clean_table_cell(value: str) -> str:
    text = str(value or "").replace("<br>", " ").replace("<br/>", " ").replace("<br />", " ")
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[*_`]+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def looks_like_empty_table_cells(cells: list[str]) -> bool:
    return sum(1 for cell in cells if cell.strip()) <= 1


def infer_descriptor_column_count(headers: list[str], rows: list[list[str]]) -> int:
    first_header = clean_table_cell(headers[0]).lower() if headers else ""
    second_header = clean_table_cell(headers[1]).lower() if len(headers) > 1 else ""
    first_data_labels = [clean_table_cell(row[0]).lower() for row in rows if row]
    second_data_labels = [clean_table_cell(row[1]).lower() for row in rows if len(row) > 1]
    if (
        len(headers) >= 5
        and (first_header in {"buffers", "buffer", "sample", "samples"} or any(label in {"ph", "(ms/cm)", "conductivity"} for label in first_data_labels))
        and (not second_header or any(re.search(r"\b\d+\s*°?c\b|conductivity|lod|temperature", label, flags=re.I) for label in second_data_labels))
    ):
        return 2
    if len(headers) >= 5 and not first_header:
        return 1
    return 0


def transposed_descriptor(cells: list[str]) -> str:
    cleaned = [clean_table_cell(cell) for cell in cells]
    first = cleaned[0] if cleaned else ""
    second = cleaned[1] if len(cleaned) > 1 else ""
    if second and re.search(r"\b\d+\s*°?c\b", second, flags=re.I) and (not first or first.lower() == "ph"):
        return f"pH at {second}"
    if first.lower() in {"(ms/cm)", "ms/cm"} and second.lower() == "conductivity":
        return "Conductivity (mS/cm)"
    if first and second:
        return f"{first} {second}".strip()
    return first or second


def extract_inline_table_header(text: str) -> str:
    normalized = re.sub(r"\s+", " ", str(text or ""))
    match = re.search(r"(\|\s*No\.?\s*\|.*?)(?=\s*\|\s*-{2,}|\s*\|\s*1\s*\|)", normalized, flags=re.I)
    if not match:
        return ""
    header = match.group(1).strip()
    return header if header.count("|") >= 3 and len(header) <= 600 else ""


def extract_inline_numbered_table_rows(text: str) -> list[str]:
    normalized = re.sub(r"\s+", " ", str(text or ""))
    rows = []
    pattern = re.compile(r"(\|\s*\d+\s*\|.*?)(?=\s*\|\s*\d+\s*\||\s*$)", flags=re.I)
    for match in pattern.finditer(normalized):
        row = match.group(1).strip()
        row = re.sub(r"\s+", " ", row)
        if row.count("|") < 3 or len(row) > 900 or is_markdown_separator(row) or looks_like_empty_table_row(row):
            continue
        rows.append(row)
    return merge_unique([], rows)


def is_markdown_separator(line: str) -> bool:
    return bool(re.search(r"^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?$", line.strip()))


def looks_like_empty_table_row(line: str) -> bool:
    cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
    return not any(cells) or sum(1 for cell in cells if cell) <= 1


def first_caption(metadata: dict, kind: str) -> str:
    visual_refs = metadata.get("visual_refs") or {}
    key = "table_captions" if kind == "table" else "figure_captions"
    captions = visual_refs.get(key) or []
    return str(captions[0]) if captions else ""


def markdown_image_links(text: str) -> list[str]:
    links = []
    for match in re.finditer(r"!\[[^\]]*\]\(([^)]+)\)", str(text or "")):
        link = match.group(1).strip().strip("<>").strip()
        if link:
            links.append(link)
    return merge_unique([], links)


def evidence_body_without_long_tables(text: str, limit: int = 900) -> str:
    lines = []
    for line in str(text or "").splitlines():
        if line.count("|") >= 2:
            continue
        if is_markdown_separator(line):
            continue
        cleaned = line.strip()
        if cleaned:
            lines.append(cleaned)
    body = re.sub(r"\s+", " ", " ".join(lines)).strip()
    return body[:limit].rstrip()


def figure_explanatory_spans(text: str) -> list[str]:
    spans = []
    for paragraph in split_paragraphs(text):
        clean = strip_markdown_images(paragraph)
        if not figure_refs_in_text(clean):
            continue
        if re.match(r"(?i)^\s*(?:fig\.?|figure)\s*\d+[a-z]?\s*[:.]", clean.strip()):
            continue
        compact = re.sub(r"\s+", " ", clean).strip()
        if 80 <= len(compact) <= 1400:
            spans.append(compact)
    return merge_unique([], spans)


def method_parameter_spans(text: str) -> list[str]:
    spans = []
    paragraphs = split_paragraphs(text)
    for paragraph in paragraphs:
        clean = strip_markdown_images(paragraph)
        if not has_method_parameter_signal(clean):
            continue
        compact = re.sub(r"\s+", " ", clean).strip()
        if len(compact) < 80:
            continue
        if len(compact) > 1400:
            compact = trim_to_method_sentences(compact)
        if compact:
            spans.append(compact)
    return merge_unique([], spans)


def split_paragraphs(text: str) -> list[str]:
    parts = re.split(r"\n\s*\n+", str(text or ""))
    if len(parts) <= 1:
        # Marker often flattens method text; fall back to sentence windows.
        sentences = re.split(r"(?<=[.!?])\s+", str(text or ""))
        windows = []
        for index, sentence in enumerate(sentences):
            if has_method_parameter_signal(sentence) or figure_refs_in_text(sentence):
                start = max(0, index - 1)
                end = min(len(sentences), index + 2)
                windows.append(" ".join(sentences[start:end]))
        return windows or parts
    return parts


def strip_markdown_images(text: str) -> str:
    return re.sub(r"!\[[^\]]*\]\([^)]+\)", " ", str(text or ""))


def figure_refs_in_text(text: str) -> set[str]:
    refs = set()
    for match in re.finditer(r"\b(?:fig|figure)\s*\.?\s*(\d+[a-z]?)\b", str(text or ""), flags=re.I):
        refs.add(match.group(1).lower())
    return refs


def first_figure_ref(text: str) -> str:
    refs = figure_refs_in_text(text)
    return sorted(refs, key=figure_ref_sort_key)[0] if refs else ""


def figure_ref_sort_key(ref: str) -> tuple[int, str]:
    match = re.match(r"(\d+)([a-z]?)", str(ref or "").lower())
    if not match:
        return (9999, str(ref))
    return (int(match.group(1)), match.group(2))


def has_method_parameter_signal(text: str) -> bool:
    lowered = str(text or "").lower()
    signals = [
        "sds-page",
        "agarose",
        "polyacrylamide",
        "stacking gel",
        "resolving gel",
        "sample buffer",
        "running buffer",
        "electrophoresis",
        "voltage",
        "constant voltage",
        "run time",
        "horizontal",
        "vertical",
        "bsa",
        "igg",
        "lysozyme",
    ]
    unit_signal = re.search(r"\b\d+(?:\.\d+)?\s*(?:%|v|kv|mv|ma|a|mm|cm|m|ml|μl|ul|kda|min|h|mM|M)\b", text, flags=re.I)
    ph_signal = re.search(r"\bpH\s*\d+(?:\.\d+)?", text, flags=re.I)
    ph_pair_signal = bool(
        re.search(r"\bpH\s*\d+(?:\.\d+)?.{0,80}\bpH\s*\d+(?:\.\d+)?", text, flags=re.I | re.S)
        and re.search(r"tris[-\s]?(?:acetate|glycine)|protein modifications", lowered, flags=re.I)
    )
    if ph_pair_signal:
        return True
    return (sum(1 for signal in signals if signal in lowered) >= 2 and bool(unit_signal or ph_signal)) or bool(
        re.search(r"\b(?:\d+(?:\.\d+)?\s*%\s*\(w/v\)|\d+\s*v|gel slab|sample buffer)\b", text, flags=re.I)
    )


def trim_to_method_sentences(text: str) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    kept = [sentence for sentence in sentences if has_method_parameter_signal(sentence)]
    if not kept:
        return text[:1400].rstrip()
    compact = " ".join(kept)
    return compact[:1400].rstrip()


def is_visual_only(text: str, metadata: dict) -> bool:
    chunk_type = str(metadata.get("chunk_type", ""))
    if chunk_type not in {"figure_context", "figure_asset_unbound"}:
        return False
    stripped = re.sub(r"!\[[^\]]*\]\([^)]+\)", " ", str(text or ""))
    return meaningful_char_count(stripped) < 80


def meaningful_char_count(text: str) -> int:
    stripped = re.sub(r"[_*#`\[\]()./\\:;\-,|<>{}\s]+", "", str(text or ""))
    return len(stripped)


def merge_unique(left: Iterable[str], right: Iterable[str]) -> list[str]:
    seen = set()
    merged = []
    for value in list(left) + list(right):
        value = str(value).strip()
        if not value or value in seen:
            continue
        seen.add(value)
        merged.append(value)
    return merged


def summarize(before: list[dict], after: list[dict], out: str) -> dict:
    def count_type(rows: list[dict]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for row in rows:
            chunk_type = str(row.get("metadata", {}).get("chunk_type", ""))
            counts[chunk_type] = counts.get(chunk_type, 0) + 1
        return dict(sorted(counts.items()))

    visual_only = sum(1 for row in after if row.get("metadata", {}).get("text_quality", {}).get("visual_only"))
    table_context = sum(1 for row in after if row.get("metadata", {}).get("table_context"))
    captions = sum(
        1
        for row in after
        if (row.get("metadata", {}).get("visual_refs", {}).get("figure_captions") or [])
        or (row.get("metadata", {}).get("visual_refs", {}).get("table_captions") or [])
    )
    return {
        "input_chunks": len(before),
        "output_chunks": len(after),
        "before_types": count_type(before),
        "after_types": count_type(after),
        "visual_only_chunks": visual_only,
        "chunks_with_caption_refs": captions,
        "table_continuations_with_context": table_context,
        "out": out,
    }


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


if __name__ == "__main__":
    main()
