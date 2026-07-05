#!/usr/bin/env python3
"""
Download approved literature full text PDFs for the RAG pipeline.

This script intentionally avoids browser automation. It downloads only PDFs
that are exposed through open-access APIs or direct public PDF links. DOI
records that cannot be downloaded this way are written to a manual queue for
library/VPN/resolver-based download by the user.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


DEFAULT_APPROVED_DOIS = "data/processed/approved_dois.txt"
DEFAULT_OUT_DIR = "data/fulltext/downloads"
DEFAULT_MANIFEST = "data/fulltext/download_manifest.csv"
DEFAULT_MANUAL_QUEUE = "data/fulltext/manual_queue.csv"
DEFAULT_USER_AGENT = "electrophoresis-rag-fulltext-downloader/0.2"

UNPAYWALL_URL = "https://api.unpaywall.org/v2/{doi}"
EUROPE_PMC_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
CROSSREF_WORK_URL = "https://api.crossref.org/works/{doi}"
SEMANTIC_SCHOLAR_URL = "https://api.semanticscholar.org/graph/v1/paper/DOI:{doi}"
OPENALEX_WORK_URL = "https://api.openalex.org/works/{doi_url}"

MANUAL_TEXT = re.compile(
    r"(sign in|log in|login|institutional access|shibboleth|single sign-on|"
    r"captcha|verify you are human|subscribe|purchase|rent this article|"
    r"access through your institution)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class DownloadTarget:
    doi: str
    title: str = ""
    source_url: str = ""


@dataclass
class DownloadResult:
    doi: str = ""
    title: str = ""
    status: str = "pending"
    method: str = ""
    source_url: str = ""
    pdf_url: str = ""
    file_path: str = ""
    content_type: str = ""
    bytes_written: int = 0
    error: str = ""

    def to_row(self) -> dict:
        return {
            "doi": self.doi,
            "title": self.title,
            "status": self.status,
            "method": self.method,
            "source_url": self.source_url,
            "pdf_url": self.pdf_url,
            "file_path": self.file_path,
            "content_type": self.content_type,
            "bytes_written": str(self.bytes_written),
            "error": self.error,
        }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download open full-text PDFs by DOI and write unresolved DOIs to a manual queue."
    )
    parser.add_argument("--approved-dois", default=DEFAULT_APPROVED_DOIS, help="TXT/CSV/JSONL file containing DOIs.")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Directory for downloaded PDFs.")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST, help="CSV manifest path.")
    parser.add_argument("--manual-queue", default=DEFAULT_MANUAL_QUEUE, help="CSV path for unresolved DOI records.")
    parser.add_argument("--email", default="", help="Contact email for Unpaywall/Crossref/OpenAlex polite usage.")
    parser.add_argument("--limit", type=int, default=0, help="Maximum DOI records to process. 0 means no limit.")
    parser.add_argument("--delay", type=float, default=1.5, help="Delay between records in seconds.")
    parser.add_argument("--timeout", type=int, default=45, help="Network timeout in seconds.")
    parser.add_argument("--max-bytes", type=int, default=80_000_000, help="Maximum PDF size to save.")
    parser.add_argument("--user-agent", default=DEFAULT_USER_AGENT, help="HTTP User-Agent.")
    parser.add_argument("--overwrite", action="store_true", help="Redownload even if manifest/file already exists.")
    parser.add_argument("--skip-unpaywall", action="store_true", help="Skip Unpaywall lookup.")
    parser.add_argument("--skip-europe-pmc", action="store_true", help="Skip Europe PMC lookup.")
    parser.add_argument("--skip-crossref", action="store_true", help="Skip Crossref direct PDF link lookup.")
    parser.add_argument("--skip-openalex", action="store_true", help="Skip OpenAlex OA PDF lookup.")
    parser.add_argument("--skip-semantic-scholar", action="store_true", help="Skip Semantic Scholar OA PDF lookup.")
    parser.add_argument(
        "--school-resolver-template",
        default="",
        help="Optional library resolver template for manual queue, e.g. https://resolver.school.edu/openurl?doi={doi}",
    )
    parser.add_argument("--dry-run", action="store_true", help="Plan work and write no PDFs.")
    args = parser.parse_args()

    targets = read_targets(Path(args.approved_dois))
    if args.limit:
        targets = targets[: args.limit]

    out_dir = Path(args.out_dir)
    manifest_path = Path(args.manifest)
    manual_queue_path = Path(args.manual_queue)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manual_queue_path.parent.mkdir(parents=True, exist_ok=True)

    existing = load_existing_manifest(manifest_path)
    results: list[DownloadResult] = []
    for index, target in enumerate(targets, start=1):
        print(f"[{index}/{len(targets)}] {target.doi}")
        try:
            result = process_target(target, args, existing, out_dir)
        except Exception as error:
            result = DownloadResult(
                doi=target.doi,
                title=target.title,
                status="download_failed",
                method="unexpected-error",
                source_url=target.source_url or doi_url(target.doi),
                error=str(error),
            )
        results.append(result)
        if not args.dry_run:
            merged = merge_results(existing, results)
            write_manifest(manifest_path, merged)
            write_manual_queue(manual_queue_path, merged, args.school_resolver_template)
        if args.delay > 0:
            time.sleep(args.delay)

    downloaded = sum(1 for result in results if result.status == "downloaded")
    unresolved = sum(1 for result in results if result.status != "downloaded")
    print(f"Processed: {len(results)}")
    print(f"Downloaded: {downloaded}")
    print(f"Unresolved/manual queue: {unresolved}")
    print(f"Manifest: {manifest_path}")
    print(f"Manual queue: {manual_queue_path}")
    print(f"PDF directory: {out_dir}")


def process_target(
    target: DownloadTarget,
    args: argparse.Namespace,
    existing: dict[str, DownloadResult],
    out_dir: Path,
) -> DownloadResult:
    previous = existing.get(normalize_doi(target.doi))
    if previous and not args.overwrite and previous.status == "downloaded" and Path(previous.file_path).exists():
        return previous

    result = DownloadResult(doi=target.doi, title=target.title, source_url=target.source_url or doi_url(target.doi))
    if args.dry_run:
        result.status = "planned"
        result.method = "dry-run"
        return result

    candidates = discover_pdf_candidates(
        target.doi,
        email=args.email,
        timeout=args.timeout,
        user_agent=args.user_agent,
        skip_unpaywall=args.skip_unpaywall,
        skip_europe_pmc=args.skip_europe_pmc,
        skip_crossref=args.skip_crossref,
        skip_openalex=args.skip_openalex,
        skip_semantic_scholar=args.skip_semantic_scholar,
    )
    for method, pdf_url in candidates:
        downloaded = download_pdf(
            pdf_url,
            out_dir / pdf_filename(target),
            timeout=args.timeout,
            user_agent=args.user_agent,
            max_bytes=args.max_bytes,
        )
        if downloaded.status == "downloaded":
            downloaded.doi = target.doi
            downloaded.title = target.title
            downloaded.method = method
            downloaded.source_url = target.source_url or doi_url(target.doi)
            return downloaded
        result.error = append_error(result.error, f"{method}: {downloaded.error}")

    result.status = "manual_required" if result.error else "oa_not_found"
    result.method = "api"
    return result


def discover_pdf_candidates(
    doi: str,
    email: str,
    timeout: int,
    user_agent: str,
    skip_unpaywall: bool,
    skip_europe_pmc: bool,
    skip_crossref: bool,
    skip_openalex: bool,
    skip_semantic_scholar: bool,
) -> list[tuple[str, str]]:
    candidates = []
    if not skip_unpaywall and email:
        candidates.extend(try_candidates(lambda: unpaywall_candidates(doi, email, timeout, user_agent), "unpaywall"))
    if not skip_europe_pmc:
        candidates.extend(try_candidates(lambda: europe_pmc_candidates(doi, timeout, user_agent), "europe-pmc"))
    if not skip_crossref:
        candidates.extend(try_candidates(lambda: crossref_pdf_candidates(doi, email, timeout, user_agent), "crossref"))
    if not skip_openalex:
        candidates.extend(try_candidates(lambda: openalex_candidates(doi, email, timeout, user_agent), "openalex"))
    if not skip_semantic_scholar:
        candidates.extend(
            try_candidates(lambda: semantic_scholar_candidates(doi, timeout, user_agent), "semantic-scholar")
        )
    return dedupe_candidates(candidates)


def try_candidates(loader, method: str) -> list[tuple[str, str]]:
    try:
        return loader()
    except Exception as error:
        print(f"{method} lookup failed: {error}")
        return []


def unpaywall_candidates(doi: str, email: str, timeout: int, user_agent: str) -> list[tuple[str, str]]:
    url = UNPAYWALL_URL.format(doi=urllib.parse.quote(doi, safe=""))
    data = fetch_json(url, {"email": email}, timeout, user_agent)
    candidates = []
    best = data.get("best_oa_location") or {}
    for key in ("url_for_pdf", "url"):
        if best.get(key):
            candidates.append(("unpaywall", best[key]))
    for location in data.get("oa_locations") or []:
        for key in ("url_for_pdf", "url"):
            if location.get(key):
                candidates.append(("unpaywall", location[key]))
    return candidates


def europe_pmc_candidates(doi: str, timeout: int, user_agent: str) -> list[tuple[str, str]]:
    data = fetch_json(
        EUROPE_PMC_URL,
        {"query": f'DOI:"{doi}"', "format": "json", "pageSize": "1"},
        timeout,
        user_agent,
    )
    candidates = []
    for result in data.get("resultList", {}).get("result", []):
        urls = result.get("fullTextUrlList", {}).get("fullTextUrl", [])
        for item in urls:
            url = item.get("url", "")
            document_style = item.get("documentStyle", "")
            if url and ("pdf" in document_style.lower() or url.lower().split("?", 1)[0].endswith(".pdf")):
                candidates.append(("europe-pmc", url))
    return candidates


def crossref_pdf_candidates(doi: str, email: str, timeout: int, user_agent: str) -> list[tuple[str, str]]:
    params = {"mailto": email} if email else {}
    url = CROSSREF_WORK_URL.format(doi=urllib.parse.quote(doi, safe=""))
    data = fetch_json(url, params, timeout, user_agent)
    candidates = []
    message = data.get("message", {})
    for item in message.get("link", []) or []:
        content_type = str(item.get("content-type", "")).lower()
        target_url = item.get("URL", "")
        if target_url and ("pdf" in content_type or target_url.lower().split("?", 1)[0].endswith(".pdf")):
            candidates.append(("crossref", target_url))
    return candidates


def openalex_candidates(doi: str, email: str, timeout: int, user_agent: str) -> list[tuple[str, str]]:
    full_doi_url = doi_url(doi)
    url = OPENALEX_WORK_URL.format(doi_url=urllib.parse.quote(full_doi_url, safe=":/"))
    params = {"mailto": email} if email else {}
    data = fetch_json(url, params, timeout, user_agent)
    candidates = []
    for location in [data.get("primary_location") or {}, data.get("best_oa_location") or {}]:
        pdf_url = location.get("pdf_url")
        if pdf_url:
            candidates.append(("openalex", pdf_url))
    for location in data.get("locations") or []:
        pdf_url = location.get("pdf_url")
        if pdf_url:
            candidates.append(("openalex", pdf_url))
    oa_url = (data.get("open_access") or {}).get("oa_url")
    if oa_url:
        candidates.append(("openalex", oa_url))
    return candidates


def semantic_scholar_candidates(doi: str, timeout: int, user_agent: str) -> list[tuple[str, str]]:
    url = SEMANTIC_SCHOLAR_URL.format(doi=urllib.parse.quote(doi, safe=""))
    data = fetch_json(url, {"fields": "title,openAccessPdf,url,externalIds"}, timeout, user_agent)
    pdf_url = (data.get("openAccessPdf") or {}).get("url")
    return [("semantic-scholar", pdf_url)] if pdf_url else []


def download_pdf(url: str, path: Path, timeout: int, user_agent: str, max_bytes: int) -> DownloadResult:
    result = DownloadResult(status="download_failed", pdf_url=url)
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": user_agent,
            "Accept": "application/pdf,text/html;q=0.8,*/*;q=0.5",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            content_type = response.headers.get("Content-Type", "")
            body = response.read(max_bytes + 1)
            if len(body) > max_bytes:
                result.error = f"PDF exceeds max bytes: {max_bytes}"
                return result
            if not looks_like_pdf(content_type, body):
                result.status = classify_non_pdf(body)
                result.content_type = content_type
                result.error = f"URL did not return a PDF: {content_type}"
                return result

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
        result.status = "downloaded"
        result.file_path = str(path)
        result.content_type = content_type
        result.bytes_written = len(body)
        return result
    except urllib.error.HTTPError as error:
        result.status = "paywalled" if error.code in {401, 402, 403} else "download_failed"
        result.error = f"HTTP {error.code}"
        return result
    except urllib.error.URLError as error:
        result.error = str(error)
        return result
    except (TimeoutError, socket.timeout) as error:
        result.error = f"timeout: {error}"
        return result
    except OSError as error:
        result.error = str(error)
        return result


def read_targets(path: Path) -> list[DownloadTarget]:
    if not path.exists():
        raise FileNotFoundError(f"Approved DOI file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return read_csv_targets(path)
    if suffix == ".jsonl":
        return read_jsonl_targets(path)
    return read_text_targets(path)


def read_csv_targets(path: Path) -> list[DownloadTarget]:
    targets = []
    with open_text(path, newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            return []
        doi_column = pick_column(reader.fieldnames, ["doi", "DOI"])
        title_column = pick_column(reader.fieldnames, ["title", "Title"])
        url_column = pick_column(reader.fieldnames, ["url", "URL", "source_url"])
        if not doi_column:
            raise ValueError(f"No DOI column found in CSV: {path}")
        for row in reader:
            doi = normalize_doi(row.get(doi_column, ""))
            if doi:
                targets.append(
                    DownloadTarget(
                        doi=doi,
                        title=normalize_cell(row.get(title_column, "")) if title_column else "",
                        source_url=normalize_cell(row.get(url_column, "")) if url_column else "",
                    )
                )
    return dedupe_targets(targets)


def read_jsonl_targets(path: Path) -> list[DownloadTarget]:
    targets = []
    with open_text(path) as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSONL at line {line_number}: {error}") from error
            doi = normalize_doi(item.get("doi") or item.get("metadata", {}).get("doi"))
            if doi:
                targets.append(
                    DownloadTarget(
                        doi=doi,
                        title=normalize_cell(item.get("title", "")),
                        source_url=normalize_cell(item.get("url") or item.get("metadata", {}).get("url")),
                    )
                )
    return dedupe_targets(targets)


def read_text_targets(path: Path) -> list[DownloadTarget]:
    targets = []
    with open_text(path) as file:
        for line in file:
            doi = normalize_doi(line)
            if doi:
                targets.append(DownloadTarget(doi=doi))
    return dedupe_targets(targets)


def load_existing_manifest(path: Path) -> dict[str, DownloadResult]:
    if not path.exists():
        return {}
    rows = {}
    with open_text(path, newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            doi = normalize_doi(row.get("doi", ""))
            if not doi:
                continue
            rows[doi] = DownloadResult(
                doi=doi,
                title=row.get("title", ""),
                status=row.get("status", ""),
                method=row.get("method", ""),
                source_url=row.get("source_url", ""),
                pdf_url=row.get("pdf_url", ""),
                file_path=row.get("file_path", ""),
                content_type=row.get("content_type", ""),
                bytes_written=int(row.get("bytes_written") or 0),
                error=row.get("error", ""),
            )
    return rows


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


def merge_results(existing: dict[str, DownloadResult], results: Iterable[DownloadResult]) -> list[DownloadResult]:
    merged = dict(existing)
    for result in results:
        merged[normalize_doi(result.doi)] = result
    return list(merged.values())


def write_manifest(path: Path, results: Iterable[DownloadResult]) -> None:
    fields = list(DownloadResult().to_row().keys())
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for result in results:
            writer.writerow(result.to_row())


def write_manual_queue(path: Path, results: Iterable[DownloadResult], resolver_template: str) -> None:
    fields = ["doi", "title", "status", "reason", "doi_url", "school_resolver_url", "source_url", "last_pdf_url"]
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for result in results:
            if result.status == "downloaded":
                continue
            writer.writerow(
                {
                    "doi": result.doi,
                    "title": result.title,
                    "status": result.status,
                    "reason": result.error or "No open PDF URL found by API",
                    "doi_url": doi_url(result.doi),
                    "school_resolver_url": build_resolver_url(result.doi, resolver_template),
                    "source_url": result.source_url,
                    "last_pdf_url": result.pdf_url,
                }
            )


def fetch_json(url: str, params: dict[str, str], timeout: int, user_agent: str) -> dict:
    full_url = f"{url}?{urllib.parse.urlencode(params)}" if params else url
    request = urllib.request.Request(
        full_url,
        headers={"User-Agent": user_agent, "Accept": "application/json,*/*;q=0.5"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return {}
        raise


def build_resolver_url(doi: str, resolver_template: str) -> str:
    if not resolver_template:
        return ""
    url = doi_url(doi)
    return resolver_template.format(
        doi=urllib.parse.quote(doi, safe="/"),
        raw_doi=doi,
        url=url,
        quoted_url=urllib.parse.quote(url, safe=""),
    )


def doi_url(doi: str) -> str:
    return f"https://doi.org/{urllib.parse.quote(doi, safe='/')}"


def pdf_filename(target: DownloadTarget) -> str:
    normalized = re.sub(r"[^a-zA-Z0-9._-]+", "_", target.doi).strip("._-")
    digest = hashlib.sha1(target.doi.encode("utf-8")).hexdigest()[:10]
    return f"{normalized[:90] or 'document'}_{digest}.pdf"


def looks_like_pdf(content_type: str, body: bytes) -> bool:
    return body[:4] == b"%PDF" or "application/pdf" in content_type.lower()


def classify_non_pdf(body: bytes) -> str:
    sample = body[:12000].decode("utf-8", errors="ignore")
    if MANUAL_TEXT.search(sample):
        return "manual_required"
    return "download_failed"


def dedupe_candidates(candidates: Iterable[tuple[str, str]]) -> list[tuple[str, str]]:
    seen = set()
    unique = []
    for method, url in candidates:
        clean_url = normalize_cell(url)
        if not clean_url or clean_url in seen:
            continue
        seen.add(clean_url)
        unique.append((method, clean_url))
    return unique


def dedupe_targets(targets: Iterable[DownloadTarget]) -> list[DownloadTarget]:
    seen = set()
    unique = []
    for target in targets:
        doi = normalize_doi(target.doi)
        if doi and doi not in seen:
            seen.add(doi)
            unique.append(DownloadTarget(doi=doi, title=target.title, source_url=target.source_url))
    return unique


def normalize_doi(value: object) -> str:
    text = normalize_cell(value)
    text = re.sub(r"^https?://(dx\.)?doi\.org/", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^doi:\s*", "", text, flags=re.IGNORECASE)
    text = text.strip().strip(".")
    match = re.search(r"10\.\d{4,9}/\S+", text, flags=re.IGNORECASE)
    return match.group(0).rstrip(".,;)]}") if match else ""


def normalize_cell(value: object) -> str:
    return str(value or "").strip()


def pick_column(columns: list[str], candidates: list[str]) -> str:
    lowered = {column.lower(): column for column in columns}
    for candidate in candidates:
        if candidate.lower() in lowered:
            return lowered[candidate.lower()]
    return ""


def append_error(left: str, right: str) -> str:
    if not right:
        return left
    if not left:
        return right
    return f"{left} | {right}"


if __name__ == "__main__":
    main()
