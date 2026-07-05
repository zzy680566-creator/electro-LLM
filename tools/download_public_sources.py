#!/usr/bin/env python3
"""
Download curated public vendor documents and open protocol pages.

The input is a JSONL source list. Rows with direct URLs can be downloaded
automatically; rows that still need URL capture are reported but skipped by
default. PDF files are saved as-is. HTML pages are saved as raw HTML and as a
simple Markdown text extraction for review and later chunking.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import re
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


DEFAULT_SOURCES = "data/raw/test/thermofisher_openwetware_sources_20260630.jsonl"
DEFAULT_OUT_DIR = "data/raw/test/public_sources_20260630"
DEFAULT_MANIFEST = "data/raw/test/public_sources_20260630_manifest.csv"
DEFAULT_USER_AGENT = "electrophoresis-rag-public-source-downloader/0.1"


@dataclass(frozen=True)
class PublicSource:
    source_id: str
    title: str
    url: str
    download_kind: str
    vendor: str = ""
    source_type: str = ""
    knowledge_layer: str = ""
    status: str = ""
    priority: str = ""
    license_note: str = ""
    notes: str = ""
    raw: dict | None = None


@dataclass
class DownloadResult:
    source_id: str = ""
    status: str = ""
    vendor: str = ""
    title: str = ""
    url: str = ""
    download_kind: str = ""
    source_type: str = ""
    knowledge_layer: str = ""
    file_path: str = ""
    markdown_path: str = ""
    content_type: str = ""
    sha256: str = ""
    bytes_written: int = 0
    error: str = ""

    def to_row(self) -> dict[str, str]:
        return {
            "source_id": self.source_id,
            "status": self.status,
            "vendor": self.vendor,
            "title": self.title,
            "url": self.url,
            "download_kind": self.download_kind,
            "source_type": self.source_type,
            "knowledge_layer": self.knowledge_layer,
            "file_path": self.file_path,
            "markdown_path": self.markdown_path,
            "content_type": self.content_type,
            "sha256": self.sha256,
            "bytes_written": str(self.bytes_written),
            "error": self.error,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Download curated public electrophoresis sources.")
    parser.add_argument("--sources", default=DEFAULT_SOURCES, help="Input JSONL source list.")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Output directory for downloaded files.")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST, help="CSV download manifest.")
    parser.add_argument("--include-unresolved", action="store_true", help="Include rows without direct URLs in report.")
    parser.add_argument("--dry-run", action="store_true", help="Write manifest plan without downloading content.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite already downloaded files.")
    parser.add_argument("--timeout", type=int, default=45, help="Network timeout in seconds.")
    parser.add_argument("--delay", type=float, default=0.5, help="Delay between downloads in seconds.")
    parser.add_argument("--max-bytes", type=int, default=80_000_000, help="Maximum response size to save.")
    parser.add_argument("--user-agent", default=DEFAULT_USER_AGENT, help="HTTP User-Agent.")
    args = parser.parse_args()

    sources = load_sources(Path(args.sources), include_unresolved=args.include_unresolved)
    out_dir = Path(args.out_dir)
    manifest = Path(args.manifest)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)

    results: list[DownloadResult] = []
    for index, source in enumerate(sources, start=1):
        print(f"[{index}/{len(sources)}] {source.source_id}")
        if args.dry_run:
            result = planned_result(source)
        elif not source.url:
            result = unresolved_result(source)
        else:
            result = download_source(source, out_dir, args)
        results.append(result)
        write_manifest(manifest, results)
        if args.delay > 0 and not args.dry_run:
            time.sleep(args.delay)

    downloaded = sum(1 for result in results if result.status == "downloaded")
    skipped = sum(1 for result in results if result.status.startswith("skipped"))
    failed = sum(1 for result in results if result.status not in {"downloaded", "planned"} and not result.status.startswith("skipped"))
    print(f"Sources: {len(results)}")
    print(f"Downloaded: {downloaded}")
    print(f"Skipped: {skipped}")
    print(f"Failed/unresolved: {failed}")
    print(f"Manifest: {manifest}")
    print(f"Output directory: {out_dir}")


def load_sources(path: Path, include_unresolved: bool = False) -> list[PublicSource]:
    if not path.exists():
        raise FileNotFoundError(f"Source list not found: {path}")
    sources = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSONL at line {line_number}: {error}") from error
            url = str(item.get("url", "")).strip()
            if not url and not include_unresolved:
                continue
            sources.append(
                PublicSource(
                    source_id=str(item.get("source_id") or item.get("id") or f"source_{line_number}"),
                    title=str(item.get("title", "")).strip(),
                    url=url,
                    download_kind=str(item.get("download_kind") or infer_download_kind(url)).strip().lower(),
                    vendor=str(item.get("vendor", "")).strip(),
                    source_type=str(item.get("source_type") or item.get("source_family") or "").strip(),
                    knowledge_layer=str(item.get("knowledge_layer") or item.get("suggested_layer") or "").strip(),
                    status=str(item.get("status", "")).strip(),
                    priority=str(item.get("priority", "")).strip(),
                    license_note=str(item.get("license_note", "")).strip(),
                    notes=str(item.get("notes", "")).strip(),
                    raw=item,
                )
            )
    return sources


def download_source(source: PublicSource, out_dir: Path, args: argparse.Namespace) -> DownloadResult:
    extension = ".pdf" if source.download_kind == "pdf" else ".html"
    target_dir = out_dir / ("pdf" if source.download_kind == "pdf" else "html")
    target_dir.mkdir(parents=True, exist_ok=True)
    file_path = target_dir / safe_filename(source.source_id or source.title, extension)

    result = base_result(source)
    result.file_path = str(file_path)
    if file_path.exists() and not args.overwrite:
        data = file_path.read_bytes()
        result.status = "skipped_existing"
        result.bytes_written = len(data)
        result.sha256 = sha256_bytes(data)
        if source.download_kind == "html":
            md_path = markdown_path_for(file_path)
            result.markdown_path = str(md_path) if md_path.exists() else ""
        return result

    try:
        body, content_type = fetch_bytes(source.url, args.timeout, args.user_agent, args.max_bytes)
    except Exception as error:
        result.status = "download_failed"
        result.error = str(error)
        return result

    if source.download_kind == "pdf" and not looks_like_pdf(body, content_type):
        result.status = "not_pdf"
        result.content_type = content_type
        result.error = f"Expected PDF but got {content_type or 'unknown content type'}"
        return result

    file_path.write_bytes(body)
    result.status = "downloaded"
    result.content_type = content_type
    result.bytes_written = len(body)
    result.sha256 = sha256_bytes(body)

    if source.download_kind == "html":
        markdown = html_to_markdown(body.decode("utf-8", errors="replace"))
        md_path = markdown_path_for(file_path)
        md_path.write_text(markdown, encoding="utf-8")
        result.markdown_path = str(md_path)

    return result


def fetch_bytes(url: str, timeout: int, user_agent: str, max_bytes: int) -> tuple[bytes, str]:
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": user_agent,
            "Accept": "application/pdf,text/html,application/xhtml+xml,*/*;q=0.5",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            content_type = response.headers.get("Content-Type", "")
            body = response.read(max_bytes + 1)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"HTTP {error.code}") from error
    except urllib.error.URLError as error:
        raise RuntimeError(str(error)) from error
    except (TimeoutError, socket.timeout) as error:
        raise RuntimeError(f"timeout: {error}") from error
    if len(body) > max_bytes:
        raise RuntimeError(f"response exceeds max bytes: {max_bytes}")
    return body, content_type


def html_to_markdown(text: str) -> str:
    text = re.sub(r"(?is)<(script|style|noscript|svg|iframe)[^>]*>.*?</\1>", "\n", text)
    text = re.sub(r"(?is)<(nav|footer|header|aside)[^>]*>.*?</\1>", "\n", text)
    text = re.sub(r"(?is)<br\s*/?>", "\n", text)
    text = re.sub(r"(?is)</(p|div|section|article|li|h[1-6]|tr)>", "\n", text)
    text = re.sub(r"(?is)<[^>]+>", " ", text)
    text = html.unescape(text)
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    return "\n".join(lines) + ("\n" if lines else "")


def write_manifest(path: Path, results: Iterable[DownloadResult]) -> None:
    fields = list(DownloadResult().to_row().keys())
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for result in results:
            writer.writerow(result.to_row())


def planned_result(source: PublicSource) -> DownloadResult:
    result = base_result(source)
    result.status = "planned" if source.url else "skipped_missing_url"
    result.error = "" if source.url else "No direct URL yet; capture source_page/link_text first."
    return result


def unresolved_result(source: PublicSource) -> DownloadResult:
    result = base_result(source)
    result.status = "skipped_missing_url"
    result.error = "No direct URL yet; capture source_page/link_text first."
    return result


def base_result(source: PublicSource) -> DownloadResult:
    return DownloadResult(
        source_id=source.source_id,
        vendor=source.vendor,
        title=source.title,
        url=source.url,
        download_kind=source.download_kind,
        source_type=source.source_type,
        knowledge_layer=source.knowledge_layer,
    )


def markdown_path_for(html_path: Path) -> Path:
    return html_path.with_suffix(".md")


def safe_filename(value: str, suffix: str) -> str:
    stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", value.strip()).strip("._-")
    stem = stem or "source"
    digest = hashlib.sha1(value.encode("utf-8")).hexdigest()[:8]
    return f"{stem[:90]}_{digest}{suffix}"


def infer_download_kind(url: str) -> str:
    return "pdf" if url.lower().split("?", 1)[0].endswith(".pdf") else "html"


def looks_like_pdf(body: bytes, content_type: str) -> bool:
    return body.startswith(b"%PDF") or "application/pdf" in content_type.lower()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().upper()


if __name__ == "__main__":
    main()
