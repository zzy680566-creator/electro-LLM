#!/usr/bin/env python3
"""
Ingest downloaded full text into Markdown and RAG chunks.

The default mode reads data/fulltext/download_manifest.csv and processes local
PDF files whose status is downloaded. The legacy literature CSV URL-fetch mode
is still available via --source-mode literature-csv.

This version supports:
- HTML pages converted with trafilatura.
- PDF files converted with Marker first, then pymupdf4llm as a fallback.

It does not bypass paywalls or authenticated publisher pages.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import tempfile
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from clean_markdown_for_rag import clean_markdown as clean_markdown_for_rag
from repair_fulltext_chunks import repair_chunks


DEFAULT_CSV_PATH = "data/raw/literature_records.csv"
DEFAULT_DOWNLOAD_MANIFEST = "data/fulltext/download_manifest.csv"
DEFAULT_OUT_ROOT = "data/fulltext"
DEFAULT_CHUNKS_OUT = "data/processed/fulltext_rag_chunks.jsonl"
DEFAULT_ASSETS_DIR = "data/fulltext/assets"
DEFAULT_MODEL_CACHE_DIR = "data/model_cache/datalab_models"
DEFAULT_RECOMMENDATION = "A-建议入库"
DEFAULT_USER_AGENT = "electrophoresis-rag-fulltext-ingest/0.1"


@dataclass(frozen=True)
class LiteratureRow:
    record_id: str
    title: str
    doi: str
    pmid: str
    url: str
    source: str
    recommendation: str
    raw: dict
    file_path: str = ""


@dataclass
class IngestResult:
    record_id: str
    title: str
    doi: str
    source_url: str
    resolved_url: str = ""
    content_type: str = ""
    fetch_status: str = "pending"
    converter: str = ""
    raw_path: str = ""
    markdown_path: str = ""
    chunk_count: int = 0
    error: str = ""

    def to_row(self) -> dict:
        return {
            "record_id": self.record_id,
            "title": self.title,
            "doi": self.doi,
            "source_url": self.source_url,
            "resolved_url": self.resolved_url,
            "content_type": self.content_type,
            "fetch_status": self.fetch_status,
            "converter": self.converter,
            "raw_path": self.raw_path,
            "markdown_path": self.markdown_path,
            "chunk_count": str(self.chunk_count),
            "error": self.error,
        }


@dataclass
class ConvertedDocument:
    markdown: str
    converter: str
    assets: list[dict]
    layout: dict | None = None


def main() -> None:
    configure_console_output()

    parser = argparse.ArgumentParser(description="Convert downloaded full text to Markdown RAG chunks.")
    parser.add_argument(
        "--source-mode",
        choices=["download-manifest", "literature-csv"],
        default="download-manifest",
        help="Input source. Default processes downloaded local PDFs from download_manifest.csv.",
    )
    parser.add_argument(
        "--download-manifest",
        default=DEFAULT_DOWNLOAD_MANIFEST,
        help="Input download_manifest.csv path for source-mode=download-manifest.",
    )
    parser.add_argument("--batch-id", default="", help="Only process download manifest rows with this batch_id.")
    parser.add_argument(
        "--file-path-prefix",
        default="",
        help="Only process download manifest rows whose file_path is under this path prefix.",
    )
    parser.add_argument(
        "--only-ingest-status",
        default="",
        help="Only process download manifest rows with this ingest_status, e.g. pending or error.",
    )
    parser.add_argument("--csv", default=DEFAULT_CSV_PATH, help="Input literature_records.csv path.")
    parser.add_argument("--out-root", default=DEFAULT_OUT_ROOT, help="Directory for raw files and Markdown.")
    parser.add_argument("--chunks-out", default=DEFAULT_CHUNKS_OUT, help="Output JSONL path for Markdown chunks.")
    parser.add_argument("--assets-dir", default=DEFAULT_ASSETS_DIR, help="Directory for extracted PDF assets.")
    parser.add_argument(
        "--clean-markdown-profile",
        default="",
        choices=["", "auto", "cheat_sheet", "protocol", "research_article", "technical_handbook", "vendor_faq_guide"],
        help="Optionally clean converted Markdown before chunking with the selected profile.",
    )
    parser.add_argument(
        "--cleaned-markdown-dir",
        default="",
        help="Directory for cleaned Markdown when --clean-markdown-profile is set. Defaults to <out-root>/cleaned_markdown.",
    )
    parser.add_argument(
        "--clean-report-dir",
        default="",
        help="Optional directory for JSON cleaning reports when --clean-markdown-profile is set.",
    )
    parser.add_argument(
        "--model-cache-dir",
        default=os.environ.get("MODEL_CACHE_DIR", DEFAULT_MODEL_CACHE_DIR),
        help="Surya/Marker model cache directory. Use an ASCII path on Windows.",
    )
    parser.add_argument(
        "--recommendation",
        default=DEFAULT_RECOMMENDATION,
        help="Only process rows whose refined_recommendation matches this value.",
    )
    parser.add_argument("--limit", type=int, default=0, help="Maximum records to process. 0 means no limit.")
    parser.add_argument("--delay", type=float, default=0.5, help="Delay between fetches in seconds.")
    parser.add_argument("--timeout", type=int, default=45, help="HTTP timeout in seconds.")
    parser.add_argument("--chunk-size", type=int, default=1800, help="Target Markdown chunk size in characters.")
    parser.add_argument("--chunk-overlap", type=int, default=180, help="Overlap between long chunks.")
    parser.add_argument(
        "--pdf-converters",
        default="marker,pymupdf4llm",
        help="Comma-separated PDF converter preference order. Supported: marker,pymupdf4llm.",
    )
    parser.add_argument("--user-agent", default=DEFAULT_USER_AGENT, help="HTTP User-Agent.")
    parser.add_argument("--dry-run", action="store_true", help="List matching records without processing.")
    parser.add_argument(
        "--include-abstract-fallback",
        action="store_true",
        help="Write abstract-only Markdown when full text conversion fails but an abstract exists.",
    )
    parser.add_argument(
        "--debug-errors",
        action="store_true",
        help="Include Python tracebacks in manifest errors for troubleshooting converter failures.",
    )
    args = parser.parse_args()
    if args.model_cache_dir:
        os.environ.setdefault("MODEL_CACHE_DIR", str(Path(args.model_cache_dir)))
    pdf_converters = parse_pdf_converters(args.pdf_converters)

    if args.source_mode == "download-manifest":
        rows = load_downloaded_rows(
            Path(args.download_manifest),
            batch_id=args.batch_id,
            file_path_prefix=args.file_path_prefix,
            only_ingest_status=args.only_ingest_status,
        )
    else:
        rows = load_rows(Path(args.csv), recommendation=args.recommendation)
    if args.limit:
        rows = rows[: args.limit]

    if args.dry_run:
        log(f"Matching records: {len(rows)}")
        for row in rows:
            log(f"{row.record_id}\t{row.doi}\t{row.url}\t{row.title}")
        return

    out_root = Path(args.out_root)
    raw_dir = out_root / "raw"
    markdown_dir = out_root / "markdown"
    cleaned_markdown_dir = Path(args.cleaned_markdown_dir) if args.cleaned_markdown_dir else out_root / "cleaned_markdown"
    clean_report_dir = Path(args.clean_report_dir) if args.clean_report_dir else None
    assets_dir = Path(args.assets_dir)
    manifest_path = out_root / "manifest.csv"
    raw_dir.mkdir(parents=True, exist_ok=True)
    markdown_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)
    Path(args.chunks_out).parent.mkdir(parents=True, exist_ok=True)

    all_chunks: list[dict] = []
    results: list[IngestResult] = []
    for index, row in progress_iter(rows, desc="Records"):
        log(f"[{index}/{len(rows)}] {row.record_id} {row.title[:80]}")
        result, chunks = ingest_one(
            row=row,
            raw_dir=raw_dir,
            markdown_dir=markdown_dir,
            timeout=args.timeout,
            user_agent=args.user_agent,
            assets_dir=assets_dir,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            pdf_converters=pdf_converters,
            include_abstract_fallback=args.include_abstract_fallback,
            fetch_remote=args.source_mode == "literature-csv",
            debug_errors=args.debug_errors,
            clean_markdown_profile=args.clean_markdown_profile,
            cleaned_markdown_dir=cleaned_markdown_dir,
            clean_report_dir=clean_report_dir,
        )
        results.append(result)
        all_chunks.extend(chunks)
        write_manifest(manifest_path, results)
        if args.delay > 0:
            time.sleep(args.delay)

    all_chunks = repair_chunks(all_chunks)
    write_jsonl(Path(args.chunks_out), all_chunks)
    log(f"Records processed: {len(results)}")
    log(f"Chunks written: {len(all_chunks)}")
    log(f"Manifest: {manifest_path}")
    log(f"Chunks: {args.chunks_out}")

    failed_count = sum(1 for result in results if result.fetch_status == "error")
    if rows and not all_chunks:
        raise RuntimeError(f"No chunks were written; {failed_count}/{len(results)} records failed. See {manifest_path}")


def configure_console_output() -> None:
    """Make progress and Chinese text appear live and legibly in PowerShell."""
    if os.name == "nt":
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32
            kernel32.SetConsoleOutputCP(65001)
            kernel32.SetConsoleCP(65001)
        except (AttributeError, OSError):
            pass

    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("PYTHONUNBUFFERED", "1")

    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace", line_buffering=True, write_through=True)
        except (OSError, ValueError):
            pass


def log(message: str = "") -> None:
    print(message, flush=True)


def progress_iter(rows: list[LiteratureRow], desc: str):
    if truthy_env("TQDM_DISABLE") or truthy_env("DISABLE_TQDM"):
        total = len(rows)
        for index, row in enumerate(rows, start=1):
            yield index, row
            log(f"Progress: {index}/{total}")
        return

    try:
        from tqdm.auto import tqdm
    except ImportError:
        total = len(rows)
        for index, row in enumerate(rows, start=1):
            yield index, row
            log(f"Progress: {index}/{total}")
        return

    for index, row in enumerate(
        tqdm(
            rows,
            desc=desc,
            unit="record",
            ascii=True,
            dynamic_ncols=False,
            file=sys.stderr,
        ),
        start=1,
    ):
        yield index, row


def truthy_env(name: str) -> bool:
    value = os.environ.get(name, "")
    return value.strip().lower() in {"1", "true", "yes", "on"}


def load_rows(csv_path: Path, recommendation: str) -> list[LiteratureRow]:
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    rows = []
    seen_keys = set()
    with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        for raw in reader:
            if normalize(raw.get("refined_recommendation")) != recommendation:
                continue
            record_id = normalize(raw.get("record_id"))
            title = normalize(raw.get("title"))
            doi = normalize(raw.get("doi"))
            url = normalize(raw.get("url")) or (f"https://doi.org/{doi}" if doi else "")
            if not record_id or not url:
                continue
            dedupe_key = make_literature_key(doi, url)
            if dedupe_key in seen_keys:
                continue
            seen_keys.add(dedupe_key)
            rows.append(
                LiteratureRow(
                    record_id=record_id,
                    title=title,
                    doi=doi,
                    pmid=normalize(raw.get("pmid")),
                    url=url,
                    source=normalize(raw.get("source")),
                    recommendation=normalize(raw.get("refined_recommendation")),
                    raw=raw,
                )
            )
    return rows


def load_downloaded_rows(
    manifest_path: Path,
    batch_id: str = "",
    file_path_prefix: str | Path = "",
    only_ingest_status: str = "",
) -> list[LiteratureRow]:
    if not manifest_path.exists():
        raise FileNotFoundError(f"Download manifest not found: {manifest_path}")

    rows = []
    seen_keys = set()
    titles = load_titles_by_doi(Path(DEFAULT_CSV_PATH))
    batch_id = normalize(batch_id)
    only_ingest_status = normalize(only_ingest_status)
    normalized_prefix = normalize_path_prefix(file_path_prefix)
    with open_text(manifest_path, newline="") as file:
        reader = csv.DictReader(file)
        for raw in reader:
            if normalize(raw.get("status")) != "downloaded":
                continue
            if batch_id and normalize(raw.get("batch_id")) != batch_id:
                continue
            if only_ingest_status and normalize(raw.get("ingest_status")) != only_ingest_status:
                continue
            file_path = normalize(raw.get("file_path"))
            if not file_path or not Path(file_path).exists():
                continue
            if normalized_prefix and not path_matches_prefix(file_path, normalized_prefix):
                continue
            doi = normalize(raw.get("doi"))
            source_url = normalize(raw.get("source_url")) or (f"https://doi.org/{doi}" if doi else file_path)
            dedupe_key = make_literature_key(doi, source_url or file_path)
            if dedupe_key in seen_keys:
                continue
            seen_keys.add(dedupe_key)
            record_id = normalize_doi(doi) or safe_stem(file_path)
            rows.append(
                LiteratureRow(
                    record_id=record_id,
                    title=normalize(raw.get("title")) or titles.get(normalize_doi(doi), "") or doi or Path(file_path).stem,
                    doi=doi,
                    pmid="",
                    url=source_url,
                    source=normalize(raw.get("method")) or "download-manifest",
                    recommendation="downloaded",
                    raw=raw,
                    file_path=file_path,
                )
            )
    return rows


def normalize_path_prefix(path: str | Path) -> str:
    text = normalize(path)
    if not text:
        return ""
    return normalize_path_for_match(text).rstrip("/")


def path_matches_prefix(file_path: str, normalized_prefix: str) -> bool:
    normalized_path = normalize_path_for_match(file_path)
    return normalized_path == normalized_prefix or normalized_path.startswith(f"{normalized_prefix}/")


def normalize_path_for_match(path: str | Path) -> str:
    return str(path).replace("\\", "/").rstrip("/").lower()


def load_titles_by_doi(csv_path: Path) -> dict[str, str]:
    if not csv_path.exists():
        return {}
    titles = {}
    with open_text(csv_path, newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            doi = normalize_doi(row.get("doi"))
            title = normalize(row.get("title"))
            if doi and title and doi not in titles:
                titles[doi] = title
    return titles


def make_literature_key(doi: str, url: str) -> str:
    normalized_doi = normalize_doi(doi)
    if normalized_doi:
        return f"doi:{normalized_doi}"
    return f"url:{normalize_url(url)}"


def ingest_one(
    row: LiteratureRow,
    raw_dir: Path,
    markdown_dir: Path,
    timeout: int,
    user_agent: str,
    assets_dir: Path,
    chunk_size: int,
    chunk_overlap: int,
    pdf_converters: list[str],
    include_abstract_fallback: bool,
    fetch_remote: bool,
    debug_errors: bool = False,
    clean_markdown_profile: str = "",
    cleaned_markdown_dir: Path | None = None,
    clean_report_dir: Path | None = None,
) -> tuple[IngestResult, list[dict]]:
    result = IngestResult(record_id=row.record_id, title=row.title, doi=row.doi, source_url=row.url)
    stem = safe_stem(row.record_id or row.doi or row.title)
    document_assets: list[dict] = []
    document_layout: object | None = None

    try:
        if row.file_path and not fetch_remote:
            raw_path = Path(row.file_path)
            if not raw_path.exists():
                raise FileNotFoundError(f"Downloaded file not found: {raw_path}")
            with raw_path.open("rb") as file:
                header = file.read(4)
            if header != b"%PDF":
                raise ValueError(f"Downloaded file is not a PDF: {raw_path}")
            converted = pdf_to_markdown(raw_path, pdf_converters, assets_dir / stem, stem)
            markdown = converted.markdown
            document_assets = converted.assets
            document_layout = converted.layout
            result.converter = converted.converter
            result.resolved_url = row.url
            result.content_type = "application/pdf"
        else:
            fetched = fetch_url(row.url, timeout=timeout, user_agent=user_agent)
            result.resolved_url = fetched["resolved_url"]
            result.content_type = fetched["content_type"]
            kind = detect_kind(result.resolved_url, result.content_type, fetched["body"])
            if kind == "pdf":
                raw_path = raw_dir / f"{stem}.pdf"
                raw_path.write_bytes(fetched["body"])
                converted = pdf_to_markdown(raw_path, pdf_converters, assets_dir / stem, stem)
                markdown = converted.markdown
                document_assets = converted.assets
                document_layout = converted.layout
                result.converter = converted.converter
            elif kind == "html":
                raw_path = raw_dir / f"{stem}.html"
                raw_path.write_bytes(fetched["body"])
                markdown = html_to_markdown(fetched["body"], url=result.resolved_url)
                result.converter = "trafilatura"
            else:
                raise ValueError(f"Unsupported content type: {result.content_type}")

        markdown = clean_markdown(markdown)
        if not markdown:
            raise ValueError("Converter returned empty Markdown")

        markdown_path = markdown_dir / f"{stem}.md"
        markdown_path.write_text(markdown, encoding="utf-8", newline="\n")
        chunk_markdown = markdown
        chunk_markdown_path = markdown_path
        if clean_markdown_profile:
            if cleaned_markdown_dir is None:
                cleaned_markdown_dir = markdown_dir.parent / "cleaned_markdown"
            clean_result = clean_markdown_for_rag(markdown, profile=clean_markdown_profile, source_path=str(markdown_path))
            cleaned_markdown_dir.mkdir(parents=True, exist_ok=True)
            chunk_markdown_path = cleaned_markdown_dir / f"{stem}.md"
            chunk_markdown_path.write_text(clean_result.cleaned_markdown, encoding="utf-8", newline="\n")
            chunk_markdown = clean_result.cleaned_markdown
            if clean_report_dir is not None:
                clean_report_dir.mkdir(parents=True, exist_ok=True)
                report_path = clean_report_dir / f"{stem}.clean_report.json"
                report_path.write_text(json.dumps(clean_result.report, ensure_ascii=False, indent=2), encoding="utf-8")
        if document_layout is not None:
            layout_path = markdown_dir / f"{stem}.marker.json"
            layout_path.write_text(json.dumps(document_layout, ensure_ascii=False, indent=2), encoding="utf-8")
        chunks = build_markdown_chunks(
            row,
            chunk_markdown,
            result.resolved_url,
            result.converter,
            chunk_size,
            chunk_overlap,
            document_assets,
        )

        result.fetch_status = "ok"
        result.raw_path = str(raw_path)
        result.markdown_path = str(chunk_markdown_path)
        result.chunk_count = len(chunks)
        return result, chunks
    except Exception as error:
        result.fetch_status = "error"
        result.error = traceback.format_exc() if debug_errors else str(error)
        if include_abstract_fallback and normalize(row.raw.get("abstract")):
            markdown = abstract_to_markdown(row)
            markdown_path = markdown_dir / f"{stem}.abstract.md"
            markdown_path.write_text(markdown, encoding="utf-8", newline="\n")
            chunks = build_markdown_chunks(
                row,
                markdown,
                row.url,
                "abstract-fallback",
                chunk_size,
                chunk_overlap,
                [],
            )
            result.fetch_status = "abstract_fallback"
            result.converter = "abstract-fallback"
            result.markdown_path = str(markdown_path)
            result.chunk_count = len(chunks)
            return result, chunks
        return result, []


def fetch_url(url: str, timeout: int, user_agent: str) -> dict:
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": user_agent,
            "Accept": "text/html,application/xhtml+xml,application/pdf,*/*",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return {
                "resolved_url": response.geturl(),
                "content_type": response.headers.get("Content-Type", ""),
                "body": response.read(),
            }
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"HTTP {error.code} fetching {url}") from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"Failed fetching {url}: {error}") from error


def detect_kind(resolved_url: str, content_type: str, body: bytes) -> str:
    lower_type = content_type.lower()
    lower_url = urllib.parse.urlparse(resolved_url).path.lower()
    if "application/pdf" in lower_type or lower_url.endswith(".pdf") or body[:4] == b"%PDF":
        return "pdf"
    if "text/html" in lower_type or "application/xhtml" in lower_type or looks_like_html(body):
        return "html"
    return "unknown"


def html_to_markdown(body: bytes, url: str) -> str:
    try:
        import trafilatura
    except ImportError as error:
        raise ImportError("HTML conversion requires: pip install trafilatura") from error

    html = body.decode("utf-8", errors="replace")
    markdown = trafilatura.extract(
        html,
        url=url,
        output_format="markdown",
        include_comments=False,
        include_tables=True,
        include_links=True,
        favor_recall=True,
    )
    return markdown or ""


def parse_pdf_converters(value: str) -> list[str]:
    converters = [item.strip().lower() for item in value.split(",") if item.strip()]
    supported = {"marker", "pymupdf4llm"}
    unknown = sorted(set(converters).difference(supported))
    if unknown:
        raise ValueError(f"Unsupported PDF converter(s): {', '.join(unknown)}")
    if not converters:
        raise ValueError("At least one PDF converter must be configured")
    return converters


def pdf_to_markdown(path: Path, converters: list[str], assets_dir: Path, stem: str) -> ConvertedDocument:
    errors = []
    for converter in converters:
        try:
            if converter == "marker":
                document = marker_pdf_to_document(path, assets_dir, stem)
            elif converter == "pymupdf4llm":
                document = ConvertedDocument(
                    markdown=pymupdf4llm_pdf_to_markdown(path),
                    converter="pymupdf4llm",
                    assets=[],
                )
            else:
                raise ValueError(f"Unsupported PDF converter: {converter}")
            if document.markdown.strip():
                return document
            errors.append(f"{converter}: returned empty Markdown")
        except Exception as error:
            errors.append(f"{converter}: {error}")
    raise RuntimeError("All PDF converters failed: " + " | ".join(errors))


def marker_pdf_to_document(path: Path, assets_dir: Path, stem: str) -> ConvertedDocument:
    ensure_marker_runtime_dirs()
    try:
        from marker.converters.pdf import PdfConverter
        from marker.models import create_model_dict
        from marker.output import text_from_rendered
    except ImportError as error:
        raise ImportError("Marker PDF conversion requires: pip install marker-pdf") from error

    converter = PdfConverter(artifact_dict=create_model_dict(), config=marker_converter_config())
    rendered = converter(str(path))
    markdown, metadata, images = text_from_rendered(rendered)
    assets = save_marker_images(images, assets_dir, stem)
    return ConvertedDocument(
        markdown=markdown or "",
        converter="marker",
        assets=assets,
        layout=safe_json_like(metadata),
    )


def marker_converter_config() -> dict:
    return {
        # Marker/pdftext otherwise uses ProcessPoolExecutor, which can fail on
        # Windows sandboxed runs when multiprocessing creates named pipes.
        "pdftext_workers": 1,
        "disable_tqdm": True,
    }


def ensure_marker_runtime_dirs() -> None:
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
    os.environ.setdefault("DISABLE_TQDM", "true")
    os.environ.setdefault("TQDM_DISABLE", "1")

    marker_tmp = Path(os.environ.get("MARKER_TMP_DIR") or Path("data/fulltext/test/marker_tmp"))
    marker_tmp.mkdir(parents=True, exist_ok=True)
    for name in ("TMP", "TEMP", "TMPDIR"):
        current = os.environ.get(name, "")
        if not current or not writable_directory(Path(current)):
            os.environ[name] = str(marker_tmp)
    tempfile.tempdir = os.environ.get("TMP") or os.environ.get("TEMP") or str(marker_tmp)

    model_cache = Path(os.environ.get("MODEL_CACHE_DIR") or DEFAULT_MODEL_CACHE_DIR)
    model_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MODEL_CACHE_DIR", str(model_cache))


def writable_directory(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path, delete=True):
            pass
        return True
    except OSError:
        return False


def save_marker_images(images: object, assets_dir: Path, stem: str) -> list[dict]:
    if not images:
        return []

    assets_dir.mkdir(parents=True, exist_ok=True)
    assets = []
    image_items = images.items() if isinstance(images, dict) else enumerate(images)

    for index, item in enumerate(image_items, start=1):
        marker_key, image = item
        key_text = str(marker_key)
        suffix = image_suffix(image)
        digest = hashlib.sha1(f"{stem}:{key_text}:{index}".encode("utf-8")).hexdigest()[:8]
        out_path = assets_dir / f"marker_image_{index:04d}_{digest}{suffix}"
        saved = save_image_like(image, out_path)
        if not saved:
            continue
        assets.append(
            {
                "asset_id": f"marker:{stem}:image:{index:04d}",
                "type": "image",
                "path": str(out_path),
                "marker_key": key_text,
                "source": "marker",
            }
        )
    return assets


def image_suffix(image: object) -> str:
    format_name = str(getattr(image, "format", "") or "").lower()
    if format_name in {"jpg", "jpeg"}:
        return ".jpg"
    if format_name in {"png", "webp", "gif", "bmp", "tiff"}:
        return f".{format_name}"
    if isinstance(image, (bytes, bytearray)):
        data = bytes(image[:16])
        if data.startswith(b"\xff\xd8"):
            return ".jpg"
        if data.startswith(b"RIFF") and b"WEBP" in data:
            return ".webp"
    text = str(image).lower()
    for suffix in (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"):
        if text.endswith(suffix):
            return ".jpg" if suffix == ".jpeg" else suffix
    return ".png"


def save_image_like(image: object, out_path: Path) -> bool:
    if hasattr(image, "save"):
        image.save(out_path)
        return True
    if isinstance(image, (bytes, bytearray)):
        out_path.write_bytes(bytes(image))
        return True
    source_path = Path(str(image))
    if source_path.exists() and source_path.is_file():
        out_path.write_bytes(source_path.read_bytes())
        return True
    return False


def safe_json_like(value: object) -> object:
    try:
        json.dumps(value, ensure_ascii=False)
        return value
    except TypeError:
        if isinstance(value, dict):
            return {str(key): safe_json_like(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [safe_json_like(item) for item in value]
        return str(value)


def pymupdf4llm_pdf_to_markdown(path: Path) -> str:
    try:
        import pymupdf4llm
    except ImportError as error:
        raise ImportError("PDF conversion requires: pip install pymupdf4llm") from error
    return pymupdf4llm.to_markdown(str(path)) or ""


def abstract_to_markdown(row: LiteratureRow) -> str:
    parts = [
        f"# {row.title}",
        "",
        f"DOI: {row.doi}" if row.doi else "",
        f"URL: {row.url}" if row.url else "",
        "",
        "## Abstract",
        "",
        normalize(row.raw.get("abstract")),
    ]
    return "\n".join(part for part in parts if part)


def clean_markdown(markdown: str) -> str:
    markdown = markdown.replace("\r\n", "\n").replace("\r", "\n")
    markdown = re.sub(r"\n{4,}", "\n\n\n", markdown)
    markdown = strip_tail_sections(markdown)
    return markdown.strip()


def strip_tail_sections(markdown: str) -> str:
    lines = markdown.splitlines()
    for index, line in enumerate(lines):
        heading = line.strip().lower().strip("# ").strip()
        if heading in {
            "references",
            "reference",
            "bibliography",
            "acknowledgements",
            "acknowledgments",
            "funding",
            "conflict of interest",
            "author contributions",
        }:
            if line.lstrip().startswith("#"):
                return "\n".join(lines[:index]).strip()
    return markdown


def build_markdown_chunks(
    row: LiteratureRow,
    markdown: str,
    resolved_url: str,
    converter: str,
    chunk_size: int,
    chunk_overlap: int,
    assets: list[dict] | None = None,
) -> list[dict]:
    chunks = []
    assets = assets or []
    asset_cursor = 0
    bound_asset_ids: set[str] = set()
    for section_index, section in enumerate(split_markdown_sections(markdown), start=1):
        section_text = section["text"].strip()
        if not section_text:
            continue
        for part_index, text in enumerate(split_text(section_text, chunk_size, chunk_overlap), start=1):
            chunk_assets = assets_for_markdown_chunk(text, assets)
            visual_refs = extract_visual_refs(text)
            if not chunk_assets and visual_refs.get("figure_captions"):
                chunk_assets, asset_cursor = next_assets_for_captions(
                    assets,
                    asset_cursor,
                    len(visual_refs["figure_captions"]),
                )
            for asset in chunk_assets:
                bound_asset_ids.add(str(asset.get("asset_id") or asset.get("path")))
            chunk_type = classify_chunk(section["heading"], text, section_index, part_index, chunk_assets, visual_refs)
            if should_skip_chunk(chunk_type, text):
                continue
            chunk_number = len(chunks) + 1
            chunks.append(
                {
                    "chunk_id": f"{row.record_id}:fulltext:{chunk_number}",
                    "record_id": row.record_id,
                    "source": "fulltext",
                    "title": row.title,
                    "text": text,
                    "metadata": {
                        "doi": row.doi,
                        "pmid": row.pmid,
                        "url": resolved_url or row.url,
                        "original_url": row.url,
                        "record_source": row.source,
                        "converter": converter,
                        "section": section["heading"],
                        "section_index": section_index,
                        "part_index": part_index,
                        "chunk_type": chunk_type,
                        "assets": chunk_assets,
                        "visual_refs": visual_refs,
                        "recommendation": row.recommendation,
                    },
                }
            )
    for asset in assets:
        asset_id = str(asset.get("asset_id") or asset.get("path"))
        if asset_id in bound_asset_ids:
            continue
        chunk_number = len(chunks) + 1
        chunks.append(
            {
                "chunk_id": f"{row.record_id}:fulltext:{chunk_number}",
                "record_id": row.record_id,
                "source": "fulltext",
                "title": row.title,
                "text": "\n".join(
                    part
                    for part in [
                        f"Title: {row.title}",
                        "Extracted visual asset from the full-text PDF.",
                        f"Asset path: {asset.get('path', '')}",
                    ]
                    if part
                ),
                "metadata": {
                    "doi": row.doi,
                    "pmid": row.pmid,
                    "url": resolved_url or row.url,
                    "original_url": row.url,
                    "record_source": row.source,
                    "converter": converter,
                    "section": "",
                    "section_index": 0,
                    "part_index": 0,
                    "chunk_type": "figure_asset_unbound",
                    "assets": [asset],
                    "visual_refs": {"image_links": [], "figure_captions": [], "table_captions": []},
                    "recommendation": row.recommendation,
                },
            }
        )
    return chunks


def next_assets_for_captions(assets: list[dict], cursor: int, caption_count: int) -> tuple[list[dict], int]:
    if caption_count <= 0 or cursor >= len(assets):
        return [], cursor
    end = min(len(assets), cursor + caption_count)
    return dedupe_assets(assets[cursor:end]), end


def assets_for_markdown_chunk(text: str, assets: list[dict]) -> list[dict]:
    if not assets:
        return []
    image_links = markdown_image_links(text)
    if not image_links:
        return []

    matched = []
    for asset in assets:
        marker_key = str(asset.get("marker_key", ""))
        asset_path = str(asset.get("path", ""))
        asset_name = Path(asset_path).name
        for link in image_links:
            link_name = Path(urllib.parse.urlparse(link).path).name
            if link in {marker_key, asset_path} or link_name in {marker_key, asset_name}:
                matched.append(asset)
                break
    return dedupe_assets(matched)


def markdown_image_links(text: str) -> list[str]:
    links = []
    for match in re.finditer(r"!\[[^\]]*\]\(([^)]+)\)", text):
        link = match.group(1).strip().strip("<>").strip()
        if link:
            links.append(link)
    return links


def extract_visual_refs(text: str) -> dict:
    refs = {
        "image_links": markdown_image_links(text),
        "figure_captions": [],
        "table_captions": [],
    }
    for line in text.splitlines():
        cleaned = line.strip()
        if not cleaned:
            continue
        if re.match(r"^(fig\.?|figure)\s*\d+[\s.:;-]", cleaned, flags=re.IGNORECASE):
            refs["figure_captions"].append(cleaned)
        elif re.match(r"^(table)\s*\d+[\s.:;-]", cleaned, flags=re.IGNORECASE):
            refs["table_captions"].append(cleaned)
    return refs


def looks_like_markdown_table(text: str) -> bool:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for index in range(len(lines) - 1):
        if "|" not in lines[index] or "|" not in lines[index + 1]:
            continue
        if re.search(r"^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?$", lines[index + 1]):
            return True
    return False


def dedupe_assets(assets: list[dict]) -> list[dict]:
    seen = set()
    unique = []
    for asset in assets:
        key = asset.get("asset_id") or asset.get("path") or json.dumps(asset, sort_keys=True, ensure_ascii=False)
        if key in seen:
            continue
        seen.add(key)
        unique.append(asset)
    return unique


def classify_chunk(
    heading: str,
    text: str,
    section_index: int,
    part_index: int,
    assets: list[dict] | None = None,
    visual_refs: dict | None = None,
) -> str:
    heading_key = heading.strip().lower().strip("# ").strip()
    heading_key = re.sub(r"[*_`]+", "", heading_key).strip()
    compact = re.sub(r"\s+", " ", text.lower())
    visual_refs = visual_refs or {}
    if assets or visual_refs.get("figure_captions") or visual_refs.get("image_links"):
        return "figure_context"
    if visual_refs.get("table_captions") or looks_like_markdown_table(text):
        return "table"
    if heading_key in {"abstract", "summary"}:
        return "abstract"
    if heading_key in {"abbreviations", "abbreviation", "symbols"}:
        return "abbreviations"
    if heading_key in {"article info", "article information", "highlights", "graphical abstract"}:
        return "front_matter"
    if heading_key in {"introduction", "background"}:
        return "introduction"
    if any(word in heading_key for word in ["method", "materials", "experimental", "protocol"]):
        return "methods"
    if any(word in heading_key for word in ["result", "discussion", "conclusion"]):
        return "results"
    if section_index <= 2 and part_index == 1 and looks_like_front_matter(compact):
        return "front_matter"
    return "body"


def looks_like_front_matter(text: str) -> bool:
    signals = [
        "article info",
        "corresponding author",
        "available online",
        "received",
        "accepted",
        "keywords",
        "copyright",
        "journal homepage",
        "all rights reserved",
    ]
    signal_count = sum(1 for signal in signals if signal in text)
    has_abstract = "abstract" in text
    has_body_heading = any(word in text for word in ["introduction", "materials", "methods", "results"])
    if not has_abstract and not has_body_heading and len(re.sub(r"\W+", "", text)) < 2500:
        return True
    return signal_count >= 2 and not (has_abstract and has_body_heading)


def should_skip_chunk(chunk_type: str, text: str) -> bool:
    if chunk_type != "front_matter":
        return False
    compact = re.sub(r"\W+", "", text.lower())
    return len(compact) < 1200 or not re.search(r"\b(abstract|introduction|method|result|discussion)\b", text, re.I)


def split_markdown_sections(markdown: str) -> list[dict]:
    sections = []
    current_heading = "Document"
    current_lines: list[str] = []

    for line in markdown.splitlines():
        if is_heading(line):
            if current_lines:
                sections.append({"heading": current_heading, "text": "\n".join(current_lines).strip()})
            current_heading = line.lstrip("#").strip() or "Untitled"
            current_lines = [line]
        else:
            current_lines.append(line)
    if current_lines:
        sections.append({"heading": current_heading, "text": "\n".join(current_lines).strip()})
    return sections


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary = best_boundary(text, start, end)
            if boundary > start + chunk_size // 2:
                end = boundary
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = adjust_chunk_start(text, max(0, end - overlap))
    return [chunk for chunk in chunks if chunk]


def best_boundary(text: str, start: int, end: int) -> int:
    candidates = [
        text.rfind("\n##", start, end),
        text.rfind("\n\n", start, end),
        text.rfind(". ", start, end),
        text.rfind("; ", start, end),
        text.rfind("。", start, end),
    ]
    return max(candidates)


def adjust_chunk_start(text: str, start: int) -> int:
    if start <= 0:
        return 0
    probe = start
    while probe < len(text) and text[probe].isalnum():
        probe += 1
    while probe < len(text) and (text[probe].isspace() or text[probe] in ".,;:)]}、，。；：）】"):
        probe += 1
    return probe if probe < len(text) else start


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_manifest(path: Path, results: list[IngestResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(IngestResult("", "", "", "").to_row().keys())
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for result in results:
            writer.writerow(result.to_row())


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


def is_heading(line: str) -> bool:
    return bool(re.match(r"^#{1,6}\s+\S", line.strip()))


def looks_like_html(body: bytes) -> bool:
    sample = body[:2048].decode("utf-8", errors="ignore").lower()
    return "<html" in sample or "<!doctype html" in sample or "<body" in sample


def safe_stem(value: str) -> str:
    normalized = re.sub(r"[^a-zA-Z0-9._-]+", "_", value).strip("._-")
    digest = hashlib.sha1(value.encode("utf-8")).hexdigest()[:10]
    return f"{normalized[:80] or 'document'}_{digest}"


def normalize_doi(value: object) -> str:
    text = normalize(value)
    text = re.sub(r"^https?://(dx\.)?doi\.org/", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^doi:\s*", "", text, flags=re.IGNORECASE)
    text = text.strip().strip(".")
    match = re.search(r"10\.\d{4,9}/\S+", text, flags=re.IGNORECASE)
    return match.group(0).rstrip(".,;)]}").lower() if match else ""


def normalize_url(value: object) -> str:
    text = normalize(value)
    if not text:
        return ""
    parsed = urllib.parse.urlsplit(text)
    scheme = parsed.scheme.lower() or "https"
    netloc = parsed.netloc.lower()
    path = parsed.path.rstrip("/")
    return urllib.parse.urlunsplit((scheme, netloc, path, "", ""))


def normalize(value: object) -> str:
    return str(value or "").strip()


if __name__ == "__main__":
    main()
