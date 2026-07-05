#!/usr/bin/env python3
"""
Register locally downloaded PDFs in the full-text download manifest.

This is for PDFs downloaded manually through a library resolver/VPN workflow.
It scans a PDF directory, validates PDF headers, infers DOI from known DOI
lists or filenames, optionally registers no-DOI PDFs by local file path,
updates download_manifest.csv, and optionally removes registered items from
manual_queue.csv.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import difflib
import shutil
import urllib.parse
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable


DEFAULT_PDF_DIR = "data/fulltext/downloads"
DEFAULT_MANIFEST = "data/fulltext/download_manifest.csv"
DEFAULT_APPROVED_DOIS = "data/processed/approved_dois.txt"
DEFAULT_MANUAL_QUEUE = "data/fulltext/manual_queue.csv"
DEFAULT_LITERATURE_CSV = "data/raw/literature_records.csv"


MANIFEST_FIELDS = [
    "doi",
    "title",
    "status",
    "method",
    "source_url",
    "pdf_url",
    "file_path",
    "content_type",
    "bytes_written",
    "error",
    "batch_id",
    "ingest_status",
]


@dataclass(frozen=True)
class PdfRecord:
    doi: str
    path: Path
    bytes_written: int
    method: str
    title: str = ""
    match_note: str = ""


def main() -> None:
    parser = argparse.ArgumentParser(description="Register local PDFs in download_manifest.csv.")
    parser.add_argument("--pdf-dir", default=DEFAULT_PDF_DIR, help="Directory containing local PDF files.")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST, help="Download manifest CSV to update.")
    parser.add_argument("--approved-dois", default=DEFAULT_APPROVED_DOIS, help="Optional DOI list for filename matching.")
    parser.add_argument("--literature-csv", default=DEFAULT_LITERATURE_CSV, help="Literature CSV used for title matching.")
    parser.add_argument("--title-threshold", type=float, default=0.82, help="Minimum fuzzy title score for PDF title matching.")
    parser.add_argument("--manual-queue", default=DEFAULT_MANUAL_QUEUE, help="Manual queue CSV to update if present.")
    parser.add_argument("--no-manual-queue-update", action="store_true", help="Do not rewrite manual_queue.csv.")
    parser.add_argument(
        "--allow-no-doi",
        action="store_true",
        help="Register valid PDFs that cannot be matched to a DOI using their local file path.",
    )
    parser.add_argument("--batch-id", default="", help="Optional batch identifier to assign to registered PDFs.")
    parser.add_argument("--move-to", default="", help="Move successfully registered PDFs to this directory before writing the manifest.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned registrations without writing files.")
    args = parser.parse_args()

    pdf_dir = Path(args.pdf_dir)
    manifest_path = Path(args.manifest)
    approved_path = Path(args.approved_dois)
    manual_queue_path = Path(args.manual_queue)

    if not pdf_dir.exists():
        raise FileNotFoundError(f"PDF directory not found: {pdf_dir}")

    known_dois = read_dois(approved_path) if approved_path.exists() else []
    existing = read_manifest(manifest_path)
    title_index = build_title_index(existing, Path(args.literature_csv))
    records, skipped = scan_pdfs(pdf_dir, known_dois, title_index, args.title_threshold, allow_no_doi=args.allow_no_doi)
    if args.move_to:
        move_to = Path(args.move_to)
        records_for_manifest = records_with_dir(records, move_to) if args.dry_run else move_records_to_dir(records, move_to)
    else:
        records_for_manifest = records
    updated, changed = merge_manifest(existing, records_for_manifest, batch_id=args.batch_id)

    print(f"PDF files scanned: {len(list(pdf_dir.glob('*.pdf')))}")
    print(f"Valid registered PDFs: {len(records)}")
    if args.move_to:
        action = "Would move" if args.dry_run else "Moved"
        print(f"{action} registered PDFs: {len(records_for_manifest)} -> {Path(args.move_to)}")
    print(f"Manifest rows changed: {changed}")
    if skipped:
        print("Skipped files:")
        for path, reason in skipped:
            print(f"  {path.name}: {reason}")

    if args.dry_run:
        for record in records_for_manifest:
            note = f" [{record.match_note}]" if record.match_note else ""
            title = f" | {record.title}" if record.title else ""
            print(f"Would register: {record.doi} -> {record.path}{note}{title}")
        return

    write_manifest(manifest_path, updated)
    if not args.no_manual_queue_update and manual_queue_path.exists():
        try:
            removed = rewrite_manual_queue(manual_queue_path, {record.doi for record in records_for_manifest if record.doi})
            print(f"Manual queue rows removed: {removed}")
        except PermissionError:
            print(f"Manual queue not updated because it is open or locked: {manual_queue_path}")
    print(f"Manifest: {manifest_path}")


def scan_pdfs(
    pdf_dir: Path,
    known_dois: list[str],
    title_index: list[dict],
    title_threshold: float,
    allow_no_doi: bool = False,
) -> tuple[list[PdfRecord], list[tuple[Path, str]]]:
    records = []
    skipped = []
    filename_map = {expected_pdf_name(doi).lower(): doi for doi in known_dois}
    sanitized_map = {sanitize_doi(doi).lower(): doi for doi in known_dois}
    compact_map = {compact_doi(doi): doi for doi in known_dois}

    for path in sorted(pdf_dir.glob("*.pdf")):
        if not is_pdf(path):
            skipped.append((path, "not a PDF or empty file"))
            continue
        doi = filename_map.get(path.name.lower())
        match_note = "expected-name" if doi else ""
        title = ""
        if not doi:
            stem = strip_known_hash(path.stem)
            doi = (
                sanitized_map.get(stem.lower())
                or infer_known_doi_from_filename(path, compact_map)
                or infer_doi_from_filename(path)
            )
            if doi:
                match_note = "filename-doi"
        title_candidates = []
        if not doi:
            title_candidates = extract_title_candidates(path)
            match = match_titles_to_doi(title_candidates, title_index, title_threshold)
            if match:
                doi = match["doi"]
                title = match.get("title", title_candidates[0] if title_candidates else "")
                match_note = f"title-score={match['score']:.3f}"
        if not doi:
            if not title_candidates:
                title_candidates = extract_title_candidates(path)
            if allow_no_doi:
                title = title_candidates[0] if title_candidates else clean_extracted_title(path.stem)
                records.append(
                    PdfRecord(
                        doi="",
                        path=path,
                        bytes_written=path.stat().st_size,
                        method="local-pdf-no-doi",
                        title=title,
                        match_note="no-doi",
                    )
                )
                continue
            title_hint = title_candidates[0] if title_candidates else ""
            reason = "could not infer DOI from filename or PDF title"
            if title_hint:
                reason += f"; extracted title: {title_hint[:120]}"
            skipped.append((path, reason))
            continue
        records.append(
            PdfRecord(
                doi=doi,
                path=path,
                bytes_written=path.stat().st_size,
                method="local-pdf-title" if match_note.startswith("title-score=") else "local-pdf",
                title=title,
                match_note=match_note,
            )
        )
    return dedupe_records(records), skipped


def records_with_dir(records: Iterable[PdfRecord], dest_dir: Path) -> list[PdfRecord]:
    return [replace(record, path=dest_dir / record.path.name) for record in records]


def move_records_to_dir(records: Iterable[PdfRecord], dest_dir: Path) -> list[PdfRecord]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    moved = []
    for record in records:
        target = dest_dir / record.path.name
        if record.path.resolve() != target.resolve():
            shutil.move(str(record.path), str(target))
        moved.append(replace(record, path=target))
    return moved


def merge_manifest(existing: dict[str, dict], records: Iterable[PdfRecord], batch_id: str = "") -> tuple[list[dict], int]:
    rows = dict(existing)
    changed = 0
    for record in records:
        key = manifest_key_for_record(record)
        before = dict(rows.get(key, {}))
        row = rows.get(key, {"doi": record.doi})
        source_url = row.get("source_url") or (doi_url(record.doi) if record.doi else str(record.path))
        previous_method = row.get("method") or ""
        row.update(
            {
                "doi": record.doi,
                "title": row.get("title") or record.title,
                "status": "downloaded",
                "method": previous_method if previous_method not in {"", "api"} else record.method,
                "source_url": source_url,
                "pdf_url": row.get("pdf_url", ""),
                "file_path": str(record.path),
                "content_type": "application/pdf",
                "bytes_written": str(record.bytes_written),
                "error": "",
                "batch_id": row.get("batch_id") or batch_id,
                "ingest_status": row.get("ingest_status") or "pending",
            }
        )
        rows[key] = row
        if before != row:
            changed += 1
    return list(rows.values()), changed


def read_manifest(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    rows = {}
    with open_text(path, newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            doi = normalize_doi(row.get("doi", ""))
            normalized_row = {field: row.get(field, "") for field in MANIFEST_FIELDS}
            normalized_row["doi"] = doi
            key = manifest_key_for_row(normalized_row)
            if key:
                rows[key] = normalized_row
    return rows


def build_title_index(existing: dict[str, dict], literature_csv: Path) -> list[dict]:
    items = []
    seen = set()

    for row in existing.values():
        doi = normalize_doi(row.get("doi", ""))
        title = normalize_title(row.get("title", ""))
        if doi and title:
            key = (doi, title)
            if key not in seen:
                items.append({"doi": doi, "title": row.get("title", ""), "normalized": title, "source": "manifest"})
                seen.add(key)

    if literature_csv.exists():
        add_title_rows(items, seen, literature_csv, "literature-csv")

    manual_queue = Path(DEFAULT_MANUAL_QUEUE)
    if manual_queue.exists():
        add_title_rows(items, seen, manual_queue, "manual-queue")

    return items


def add_title_rows(items: list[dict], seen: set, path: Path, source: str) -> None:
    with open_text(path, newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            doi = normalize_doi(row.get("doi", ""))
            title = normalize_title(row.get("title", ""))
            if not doi or not title:
                continue
            key = (doi, title)
            if key in seen:
                continue
            items.append({"doi": doi, "title": row.get("title", ""), "normalized": title, "source": source})
            seen.add(key)


def write_manifest(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in MANIFEST_FIELDS})


def rewrite_manual_queue(path: Path, registered_dois: set[str]) -> int:
    with open_text(path, newline="") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames or []
        rows = [row for row in reader]

    kept = []
    removed = 0
    for row in rows:
        doi = normalize_doi(row.get("doi", ""))
        if doi in registered_dois:
            removed += 1
        else:
            kept.append(row)

    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(kept)
    return removed


def read_dois(path: Path) -> list[str]:
    dois = []
    with open_text(path) as file:
        for line in file:
            doi = normalize_doi(line)
            if doi:
                dois.append(doi)
    return sorted(set(dois))


def extract_pdf_title(path: Path) -> str:
    metadata_title = extract_pdf_metadata_title(path)
    page_title = extract_pdf_first_page_title(path)
    if metadata_title and title_quality(metadata_title) >= title_quality(page_title):
        return metadata_title
    return page_title or metadata_title


def extract_title_candidates(path: Path) -> list[str]:
    candidates = [
        filename_title_candidate(path),
        extract_pdf_title(path),
    ]
    unique = []
    seen = set()
    for candidate in candidates:
        candidate = clean_extracted_title(candidate)
        key = normalize_title(candidate)
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(candidate)
    return unique


def filename_title_candidate(path: Path) -> str:
    stem = strip_known_hash(path.stem)
    stem = re.sub(r"^10\.\d{4,9}[_./-][^_]+_", " ", stem, flags=re.IGNORECASE)
    stem = re.sub(r"^electrophoresis\s*-\s*\d{4}\s*-\s*[^-]+-", " ", stem, flags=re.IGNORECASE)
    stem = stem.replace("_", " ")
    stem = stem.replace("‐", "-").replace("‑", "-").replace("–", "-").replace("—", "-")
    stem = re.sub(r"\s+", " ", stem)
    return clean_extracted_title(stem)


def extract_pdf_metadata_title(path: Path) -> str:
    try:
        import fitz
    except ImportError:
        return ""

    try:
        with fitz.open(path) as document:
            metadata = document.metadata or {}
            return clean_extracted_title(metadata.get("title", ""))
    except Exception:
        return ""


def extract_pdf_first_page_title(path: Path) -> str:
    try:
        import fitz
    except ImportError:
        return ""

    try:
        with fitz.open(path) as document:
            if not document:
                return ""
            text = document[0].get_text("text") or ""
    except Exception:
        return ""

    lines = []
    for raw_line in text.splitlines()[:80]:
        line = clean_extracted_title(raw_line)
        if not line or looks_like_pdf_noise(line):
            continue
        lines.append(line)

    candidates = []
    for start in range(min(10, len(lines))):
        current = []
        for line in lines[start : start + 5]:
            current.append(line)
            candidate = clean_extracted_title(" ".join(current))
            if 25 <= len(candidate) <= 260:
                candidates.append(candidate)
    if not candidates:
        return ""
    return max(candidates, key=title_quality)


def clean_extracted_title(value: object) -> str:
    text = str(value or "")
    text = re.sub(r"\s+", " ", text)
    text = text.strip(" \t\r\n-–—:;|")
    return text


def looks_like_pdf_noise(text: str) -> bool:
    lowered = text.lower()
    if re.search(r"^(doi|http|www\.|issn|isbn|copyright|©|journal|volume|vol\.|issue|page)\b", lowered):
        return True
    if re.fullmatch(r"[\d\s.,:/()\-–—]+", text):
        return True
    if len(text) < 6:
        return True
    return False


def title_quality(title: str) -> int:
    if not title:
        return 0
    normalized = normalize_title(title)
    word_count = len(normalized.split())
    score = min(len(normalized), 220) + word_count * 6
    if re.search(r"\b(electrophoresis|sds|page|gel|capillary|protein|agarose|buffer)\b", normalized):
        score += 40
    if looks_like_pdf_noise(title):
        score -= 100
    return score


def match_title_to_doi(title: str, title_index: list[dict], threshold: float) -> dict | None:
    normalized = normalize_title(title)
    if not normalized or not title_index:
        return None

    best: dict | None = None
    for item in title_index:
        score = title_similarity(normalized, item["normalized"])
        if best is None or score > best["score"]:
            best = {**item, "score": score}

    if best and best["score"] >= threshold:
        return best
    return None


def match_titles_to_doi(titles: list[str], title_index: list[dict], threshold: float) -> dict | None:
    best: dict | None = None
    for title in titles:
        match = match_title_to_doi(title, title_index, threshold)
        if match and (best is None or match["score"] > best["score"]):
            best = match
    return best


def title_similarity(left: str, right: str) -> float:
    if not left or not right:
        return 0.0
    sequence_score = difflib.SequenceMatcher(None, left, right).ratio()
    left_words = set(left.split())
    right_words = set(right.split())
    if not left_words or not right_words:
        return sequence_score
    token_score = len(left_words & right_words) / len(left_words | right_words)
    containment = len(left_words & right_words) / min(len(left_words), len(right_words))
    return max(sequence_score, 0.55 * token_score + 0.45 * containment)


def is_pdf(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    with path.open("rb") as file:
        return file.read(4) == b"%PDF"


def dedupe_records(records: Iterable[PdfRecord]) -> list[PdfRecord]:
    by_key = {}
    for record in records:
        key = manifest_key_for_record(record)
        current = by_key.get(key)
        if current is None or record.bytes_written > current.bytes_written:
            by_key[key] = record
    return list(by_key.values())


def manifest_key_for_record(record: PdfRecord) -> str:
    if record.doi:
        return f"doi:{record.doi}"
    return f"file:{normalize_file_key(record.path)}"


def manifest_key_for_row(row: dict) -> str:
    doi = normalize_doi(row.get("doi", ""))
    if doi:
        return f"doi:{doi}"
    file_path = str(row.get("file_path") or "").strip()
    if file_path:
        return f"file:{normalize_file_key(Path(file_path))}"
    return ""


def normalize_file_key(path: Path) -> str:
    return str(path).replace("\\", "/").lower()


def expected_pdf_name(doi: str) -> str:
    normalized = re.sub(r"[^a-zA-Z0-9._-]+", "_", doi).strip("._-")
    digest = hashlib.sha1(doi.encode("utf-8")).hexdigest()[:10]
    return f"{normalized[:90] or 'document'}_{digest}.pdf"


def sanitize_doi(doi: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", doi).strip("._-")[:90]


def compact_doi(doi: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", doi.lower())


def normalize_title(value: object) -> str:
    text = str(value or "").lower()
    text = text.replace("‐", "-").replace("‑", "-").replace("–", "-").replace("—", "-")
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[_*`]+", " ", text)
    text = re.sub(r"[^a-z0-9α-ωµμ+-]+", " ", text)
    text = re.sub(r"\b(the|a|an)\b", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def strip_known_hash(stem: str) -> str:
    return re.sub(r"_[0-9a-f]{10}$", "", stem, flags=re.IGNORECASE)


def infer_known_doi_from_filename(path: Path, compact_map: dict[str, str]) -> str:
    compact_name = compact_doi(path.stem)
    matches = [doi for compact, doi in compact_map.items() if compact and compact in compact_name]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        return sorted(matches, key=len, reverse=True)[0]
    return ""


def infer_doi_from_filename(path: Path) -> str:
    stem = strip_known_hash(path.stem)
    match = re.search(r"10\.\d{4,9}[_/].+", stem, flags=re.IGNORECASE)
    if not match:
        return ""
    text = match.group(0).replace("_", "/", 1)
    return normalize_doi(text)


def normalize_doi(value: object) -> str:
    text = str(value or "").strip()
    text = re.sub(r"^https?://(dx\.)?doi\.org/", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^doi:\s*", "", text, flags=re.IGNORECASE)
    text = text.strip().strip(".")
    match = re.search(r"10\.\d{4,9}/\S+", text, flags=re.IGNORECASE)
    return match.group(0).rstrip(".,;)]}").lower() if match else ""


def doi_url(doi: str) -> str:
    return f"https://doi.org/{urllib.parse.quote(doi, safe='/')}"


def open_text(path: Path, newline: str | None = None):
    for encoding in ("utf-8-sig", "utf-16", "gb18030"):
        try:
            file = path.open("r", encoding=encoding, newline=newline)
            file.read(4096)
            file.seek(0)
            return file
        except UnicodeDecodeError:
            file.close()
    return path.open("r", encoding="utf-8", errors="replace", newline=newline)


if __name__ == "__main__":
    main()
