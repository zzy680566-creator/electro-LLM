#!/usr/bin/env python3
"""Extract PDF tables to structured JSON with pdfplumber.

The output is intentionally simple and stable for RAG post-processing:
one JSON file per DOI/PDF containing table objects with page numbers,
captions inferred from nearby text, columns, and rows.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path


DEFAULT_MANIFEST = "data/fulltext/download_manifest.csv"
DEFAULT_OUT_DIR = "data/fulltext/tables"


@dataclass(frozen=True)
class PdfRecord:
    doi: str
    title: str
    file_path: Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract structured tables from downloaded PDFs.")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST, help="download_manifest.csv path.")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Output directory for table JSON files.")
    parser.add_argument("--limit", type=int, default=0, help="Maximum downloaded PDFs to process. 0 means all.")
    parser.add_argument("--pages", default="", help="Optional 1-based page list/ranges, e.g. 2,4-6.")
    parser.add_argument("--min-rows", type=int, default=2, help="Minimum non-empty rows required to keep a table.")
    args = parser.parse_args()

    try:
        import pdfplumber  # noqa: F401
    except ImportError as error:
        raise ImportError("This tool requires pdfplumber. Install with: pip install pdfplumber") from error

    records = load_downloaded_records(Path(args.manifest))
    if args.limit:
        records = records[: args.limit]
    page_filter = parse_pages(args.pages)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    for record in records:
        tables = extract_record_tables(record, page_filter=page_filter, min_rows=args.min_rows)
        out_path = out_dir / f"{safe_stem(record.doi or record.file_path.stem)}.json"
        payload = {
            "doi": record.doi,
            "title": record.title,
            "source_pdf": str(record.file_path),
            "table_count": len(tables),
            "tables": tables,
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        summary.append({"doi": record.doi, "tables": len(tables), "out": str(out_path)})

    summary_path = out_dir / "_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"pdfs": len(records), "tables": sum(item["tables"] for item in summary), "out_dir": str(out_dir)}, ensure_ascii=False, indent=2))


def load_downloaded_records(manifest_path: Path) -> list[PdfRecord]:
    rows = []
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        for raw in reader:
            if (raw.get("status") or "").strip() != "downloaded":
                continue
            file_path = Path((raw.get("file_path") or "").strip())
            if not file_path.exists():
                continue
            rows.append(
                PdfRecord(
                    doi=(raw.get("doi") or "").strip(),
                    title=(raw.get("title") or "").strip() or (raw.get("doi") or "").strip() or file_path.stem,
                    file_path=file_path,
                )
            )
    return rows


def extract_record_tables(record: PdfRecord, page_filter: set[int] | None, min_rows: int) -> list[dict]:
    import pdfplumber

    tables = []
    with pdfplumber.open(record.file_path) as pdf:
        previous_caption = ""
        for page_index, page in enumerate(pdf.pages, start=1):
            if page_filter and page_index not in page_filter:
                continue
            page_text = page.extract_text(x_tolerance=1, y_tolerance=3) or ""
            captions = table_captions_from_text(page_text)
            tables.extend(extract_text_line_tables(record, page_text, page_index))
            raw_tables = page.extract_tables(table_settings=table_settings())
            for table_index, raw_table in enumerate(raw_tables, start=1):
                normalized = normalize_table(raw_table)
                if len(normalized) < min_rows:
                    continue
                columns, data_rows = split_header_rows(normalized)
                if not data_rows:
                    continue
                caption = caption_for_table(captions, table_index, previous_caption)
                if caption:
                    previous_caption = caption
                table_number = infer_table_number(caption) or f"p{page_index}-{table_index}"
                table_id = f"{record.doi}:table:{table_number}" if record.doi else f"{safe_stem(record.file_path.stem)}:table:{table_number}"
                tables.append(
                    {
                        "table_id": table_id,
                        "table_number": str(table_number),
                        "caption": caption,
                        "page": page_index,
                        "page_table_index": table_index,
                        "columns": columns,
                        "rows": data_rows,
                        "raw_rows": normalized,
                    }
                )
    return merge_split_tables(tables)


def extract_text_line_tables(record: PdfRecord, page_text: str, page_index: int) -> list[dict]:
    lines = [line.strip() for line in page_text.splitlines() if line.strip()]
    tables = []
    for index, line in enumerate(lines):
        if not is_caption_line(line):
            continue
        block = lines[index : next_caption_index(lines, index + 1)]
        caption = line
        table_number = infer_table_number(caption) or f"p{page_index}-{len(tables) + 1}"
        parsed = parse_text_table(caption, block)
        if not parsed:
            continue
        columns, rows = parsed
        tables.append(
            {
                "table_id": f"{record.doi}:table:{table_number}" if record.doi else f"{safe_stem(record.file_path.stem)}:table:{table_number}",
                "table_number": str(table_number),
                "caption": caption,
                "page": page_index,
                "page_table_index": len(tables) + 1,
                "columns": columns,
                "rows": rows,
                "raw_rows": rows,
                "parser": "pdfplumber_text_lines",
            }
        )
    return tables


def next_caption_index(lines: list[str], start: int) -> int:
    for index in range(start, len(lines)):
        if is_caption_line(lines[index]):
            return index
    return len(lines)


def is_caption_line(line: str) -> bool:
    text = line.strip()
    if re.match(r"^TABLE\s+\d+[a-z]?\b", text):
        return True
    if re.match(r"^Table\s+\d+[a-z]?\s*$", text):
        return True
    return bool(re.match(r"^Table\s+\d+[a-z]?(?:\s*[:.]\s+|\s+(?!,))", text))


def parse_text_table(caption: str, block: list[str]) -> tuple[list[str], list[list[str]]] | None:
    caption_lower = caption.lower()
    text = "\n".join(block)
    if "profile analysis" in caption_lower and "protein bands" in caption_lower:
        rows = parse_band_profile_rows(block)
        if rows:
            return ["Band no.", "Mol. Wt. (kDa)", "Relative Front (Rf)", "Volume (Int)", "Band %", "Lane %"], rows
    if "total protein" in caption_lower and "odap" in caption_lower:
        rows = parse_total_protein_rows(block)
        if rows:
            return ["Variety", "Protein amount", "Albumins", "Globulins", "Glutelins", "Prolamins", "ODAP content (%)"], rows
    if "parameters of elfa" in caption_lower:
        rows = parse_elfa_buffer_rows(block)
        if rows:
            return ["buffer", "LOD of eLFA, pg/mL", "temperature of nitrocellulose membrane, °C"], rows
    if "sub-fragment analysis" in text.lower() or "sub-fragment analysis" in caption_lower:
        rows = parse_igg_subfragment_rows(block)
        if rows:
            return ["Sample Name", "Non-reducing CE-SDS", "Tris-acetate SDS-PAGE", "Tris-glycine SDS-PAGE"], rows
    if "s-change" in caption_lower:
        rows = parse_amino_table1_rows(block)
        if rows:
            return ["No.", "AA", "pKa", "AA char.", "zsc", "z", "S-CHANGE"], rows
    if "physicochemical parameters" in caption_lower:
        rows = parse_amino_table2_rows(block)
        if rows:
            return ["No.", "AA", "tm (min)", "mobility", "R'e (pm)", "Rf (pm)", "R0 (pm)", "z", "z/R0", "z/Rf"], rows
    return None


def parse_band_profile_rows(block: list[str]) -> list[list[str]]:
    rows = []
    pattern = re.compile(r"^(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d,]+)\s+([\d.]+)\s+([\d.]+)\b")
    for line in block:
        match = pattern.match(line)
        if match:
            rows.append(list(match.groups()))
    return rows


def parse_total_protein_rows(block: list[str]) -> list[list[str]]:
    rows = []
    pattern = re.compile(r"^(.+?)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\b")
    for line in block:
        match = pattern.match(line)
        if not match:
            continue
        name = match.group(1).strip()
        if not any(key in name.lower() for key in ["nirmal", "prateek", "bio"]):
            continue
        rows.append([name, *match.groups()[1:]])
    return rows


def parse_elfa_buffer_rows(block: list[str]) -> list[list[str]]:
    rows = []
    pattern = re.compile(r"^(#\d+\.\s+.*?)\s+(\d+)\s+(\d+\s*±\s*\d+)\b")
    for index, line in enumerate(block):
        match = pattern.match(line)
        if not match:
            continue
        buffer, lod, temperature = match.groups()
        if index + 1 < len(block) and not re.match(r"^#\d+\.", block[index + 1]) and re.search(r"\bpH\s*\d", block[index + 1]):
            buffer = f"{buffer} {block[index + 1]}"
        rows.append([buffer.strip(), lod, temperature])
    return rows


def parse_igg_subfragment_rows(block: list[str]) -> list[list[str]]:
    for index, line in enumerate(block):
        match = re.search(r"(IgG reference standard)\s+([\d.]+%)\s+Tris-acetate\s+Tris-glycine", line)
        if not match:
            continue
        tris_acetate = ""
        tris_glycine = ""
        if index + 1 < len(block):
            values = re.findall(r"\d+(?:\.\d+)?%", block[index + 1])
            if len(values) >= 2:
                tris_acetate, tris_glycine = values[:2]
        return [[match.group(1), match.group(2), tris_acetate, tris_glycine]]
    return []


def parse_amino_table1_rows(block: list[str]) -> list[list[str]]:
    rows = []
    pattern = re.compile(r"^(\d+)\s+([A-Z][a-z]{2})\s+([\d.]+\s*±\s*[\d.]+)\s+([A-Za-z]+)\s+([−\-\d.]+)\s+([\d.]+)\s+(.+)$")
    for line in block:
        match = pattern.match(line)
        if not match:
            continue
        rows.append([normalize_minus(value) for value in match.groups()])
    return rows


def parse_amino_table2_rows(block: list[str]) -> list[list[str]]:
    rows = []
    pattern = re.compile(
        r"^(\d+)\s+([A-Z][a-z]{2})\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([−\-\d.]+)\s+([\d.]+)\s+([\d.]+)\b"
    )
    for line in block:
        match = pattern.match(line)
        if not match:
            continue
        rows.append([normalize_minus(value) for value in match.groups()])
    return rows


def normalize_minus(value: str) -> str:
    return str(value).replace("−", "-").strip()


def table_settings() -> dict:
    return {
        "vertical_strategy": "lines",
        "horizontal_strategy": "lines",
        "snap_tolerance": 3,
        "join_tolerance": 3,
        "edge_min_length": 3,
        "min_words_vertical": 2,
        "min_words_horizontal": 1,
        "intersection_tolerance": 3,
        "text_x_tolerance": 2,
        "text_y_tolerance": 3,
    }


def normalize_table(raw_table: list[list[object]]) -> list[list[str]]:
    rows = []
    for raw_row in raw_table or []:
        row = [clean_cell(cell) for cell in raw_row]
        if any(row):
            rows.append(row)
    return rows


def clean_cell(value: object) -> str:
    text = str(value or "")
    text = text.replace("\r", "\n")
    text = re.sub(r"[ \t]*\n[ \t]*", "<br>", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_header_rows(rows: list[list[str]]) -> tuple[list[str], list[list[str]]]:
    if not rows:
        return [], []
    header_count = infer_header_count(rows)
    header_rows = rows[:header_count]
    data_rows = rows[header_count:]
    width = max(len(row) for row in rows)
    columns = []
    for col_index in range(width):
        parts = []
        for row in header_rows:
            if col_index < len(row) and row[col_index]:
                parts.append(row[col_index])
        columns.append(clean_header(" / ".join(parts)) or f"column_{col_index + 1}")
    data_rows = [pad_row(row, width) for row in data_rows if any(row)]
    return columns, data_rows


def infer_header_count(rows: list[list[str]]) -> int:
    if len(rows) <= 1:
        return 1
    first = " ".join(rows[0]).lower()
    second = " ".join(rows[1]).lower()
    if mostly_numeric(rows[0]):
        return 0
    if not mostly_numeric(rows[1]) and any(word in first + " " + second for word in ["no", "sample", "buffer", "variety", "protein", "band", "aa"]):
        return 2
    return 1


def mostly_numeric(row: list[str]) -> bool:
    cells = [cell for cell in row if cell]
    if not cells:
        return False
    numeric = sum(1 for cell in cells if re.fullmatch(r"[$±+\-*/().,\d\s]+", cell))
    return numeric / len(cells) >= 0.6


def clean_header(text: str) -> str:
    text = re.sub(r"\s*/\s*$", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def pad_row(row: list[str], width: int) -> list[str]:
    return row + [""] * max(0, width - len(row))


def table_captions_from_text(text: str) -> list[str]:
    captions = []
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for index, line in enumerate(lines):
        if re.match(r"(?i)^table\s+\d+[a-z]?\b", line):
            parts = [line]
            for follower in lines[index + 1 : index + 3]:
                if re.match(r"(?i)^(fig|figure|table)\s+\d+|^(abstract|introduction|materials|results|discussion|references)\b", follower):
                    break
                if len(" ".join(parts)) + len(follower) > 500:
                    break
                parts.append(follower)
            captions.append(" ".join(parts))
    return captions


def caption_for_table(captions: list[str], table_index: int, previous_caption: str) -> str:
    if captions:
        return captions[min(table_index - 1, len(captions) - 1)]
    return previous_caption


def infer_table_number(caption: str) -> str:
    match = re.search(r"(?i)\btable\s+(\d+[a-z]?)\b", caption or "")
    return match.group(1).lower() if match else ""


def merge_split_tables(tables: list[dict]) -> list[dict]:
    merged: list[dict] = []
    for table in tables:
        if (
            merged
            and table.get("caption")
            and table.get("caption") == merged[-1].get("caption")
            and table.get("columns") == merged[-1].get("columns")
        ):
            merged[-1]["rows"].extend(table.get("rows") or [])
            merged[-1]["raw_rows"].extend(table.get("raw_rows") or [])
            merged[-1]["continued_pages"] = sorted(set((merged[-1].get("continued_pages") or [merged[-1]["page"]]) + [table["page"]]))
            continue
        merged.append(table)
    return merged


def parse_pages(value: str) -> set[int] | None:
    value = value.strip()
    if not value:
        return None
    pages = set()
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            start, end = item.split("-", 1)
            pages.update(range(int(start), int(end) + 1))
        else:
            pages.add(int(item))
    return pages


def safe_stem(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", value).strip("._-") or "document"


if __name__ == "__main__":
    main()
