#!/usr/bin/env python3
"""
Discover and score public electrophoresis source candidates.

The script starts from curated landing pages or direct source rows, extracts
links from HTML pages, scores URL/title relevance, and writes candidate JSONL
and CSV files for review. It does not download final content for ingestion;
pass reviewed candidates to tools/download_public_sources.py.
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
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterable


DEFAULT_LANDING_SOURCES = ""
DEFAULT_QUERIES = "data/raw/test/thermofisher_openwetware_search_queries_20260630.txt"
DEFAULT_OUT_JSONL = "data/raw/test/public_sources_to_download_20260630.jsonl"
DEFAULT_OUT_CSV = "data/raw/test/public_source_candidates_20260630.csv"
DEFAULT_USER_AGENT = "electrophoresis-rag-source-discovery/0.1"

BUILTIN_LANDING_URLS = [
    {
        "source_id": "thermofisher_protein_gel_electrophoresis_landing",
        "vendor": "Thermo Fisher Scientific",
        "url": "https://www.thermofisher.com/us/en/home/life-science/protein-biology/protein-gel-electrophoresis.html",
        "title": "Protein Gel Electrophoresis",
        "download_kind": "html",
        "source_type": "vendor_resource_page",
        "knowledge_layer": "vendor_manual_protocol",
    },
    {
        "source_id": "thermofisher_precast_protein_gels_brochure_pdf",
        "vendor": "Thermo Fisher Scientific",
        "url": "https://documents.thermofisher.com/TFS-Assets/BID/brochures/precast-protein-gels-brochure.pdf",
        "title": "Choose the right protein gel to get publication-quality results the first time",
        "download_kind": "pdf",
        "source_type": "vendor_pdf",
        "knowledge_layer": "vendor_manual_protocol",
    },
    {
        "source_id": "openwetware_sauer_bistris_sds_page",
        "vendor": "OpenWetWare",
        "url": "https://openwetware.org/wiki/Sauer%3Abis-Tris_SDS-PAGE%2C_the_very_best",
        "title": "Sauer:bis-Tris SDS-PAGE, the very best",
        "download_kind": "html",
        "source_type": "open_protocol_html",
        "knowledge_layer": "open_protocol",
    },
    {
        "source_id": "openwetware_agarose_gel_electrophoresis",
        "vendor": "OpenWetWare",
        "url": "https://openwetware.org/wiki/Agarose_gel_electrophoresis",
        "title": "Agarose gel electrophoresis",
        "download_kind": "html",
        "source_type": "open_protocol_html",
        "knowledge_layer": "open_protocol",
    },
    {
        "source_id": "openwetware_western_blot",
        "vendor": "OpenWetWare",
        "url": "https://openwetware.org/wiki/Western_blot",
        "title": "Western blot",
        "download_kind": "html",
        "source_type": "open_protocol_html",
        "knowledge_layer": "open_protocol",
    },
]

HIGH_VALUE_TERMS = {
    "electrophoresis": 0.18,
    "protein gel": 0.18,
    "gel electrophoresis": 0.22,
    "sds-page": 0.28,
    "sds page": 0.28,
    "native page": 0.2,
    "agarose": 0.22,
    "western blot": 0.18,
    "transfer": 0.08,
    "troubleshooting": 0.28,
    "troubleshoot": 0.28,
    "protocol": 0.22,
    "handbook": 0.22,
    "manual": 0.2,
    "guide": 0.16,
    "critical step": 0.22,
    "tips": 0.12,
    "buffer": 0.1,
    "voltage": 0.12,
    "current": 0.12,
    "staining": 0.12,
    "sample preparation": 0.14,
    "precast gel": 0.12,
    "novex": 0.08,
    "mini-protean": 0.12,
}

PROTOCOL_TERMS = {"protocol", "procedure", "method", "recipe", "critical step", "tips", "buffer"}
TROUBLESHOOTING_TERMS = {"troubleshooting", "troubleshoot", "problem", "smear", "bands", "no bands", "transfer"}
VENDOR_MANUAL_TERMS = {"manual", "handbook", "guide", "brochure", "user guide", "technical handbook"}
LOW_VALUE_TERMS = {
    "cart": 0.3,
    "shopping": 0.3,
    "webinar": 0.18,
    "event": 0.12,
    "news": 0.1,
    "press": 0.15,
    "career": 0.25,
    "login": 0.25,
    "register": 0.15,
    "quote": 0.2,
    "checkout": 0.3,
}


@dataclass(frozen=True)
class LandingSource:
    source_id: str
    vendor: str
    url: str
    title: str = ""
    download_kind: str = ""
    source_type: str = ""
    knowledge_layer: str = ""


@dataclass
class Candidate:
    source_id: str
    vendor: str
    url: str
    title: str
    download_kind: str
    source_type: str
    knowledge_layer: str
    status: str
    relevance_score: float
    protocol_score: float
    troubleshooting_score: float
    vendor_manual_score: float
    downloadability_score: float
    risk_score: float
    total_score: float
    recommended_action: str
    matched_terms: list[str] = field(default_factory=list)
    source_page: str = ""
    notes: str = ""


class LinkExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[dict[str, str]] = []
        self._current: dict[str, str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "a":
            return
        attr_map = {key.lower(): value or "" for key, value in attrs}
        href = attr_map.get("href", "").strip()
        if href:
            self._current = {"href": href, "text": "", "title": attr_map.get("title", "")}

    def handle_data(self, data: str) -> None:
        if self._current is not None:
            self._current["text"] += data

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "a" and self._current is not None:
            self.links.append(self._current)
            self._current = None


def main() -> None:
    parser = argparse.ArgumentParser(description="Discover public electrophoresis source candidates.")
    parser.add_argument(
        "--landing-sources",
        default=DEFAULT_LANDING_SOURCES,
        help="Optional JSONL curated landing/source list. Empty default uses built-in seed pages.",
    )
    parser.add_argument("--landing-url", action="append", default=[], help="Extra landing page URL to crawl.")
    parser.add_argument("--queries", default=DEFAULT_QUERIES, help="Text file with one search query per line.")
    parser.add_argument("--query", action="append", default=[], help="Extra search query.")
    parser.add_argument("--skip-search", action="store_true", help="Do not fetch search result pages.")
    parser.add_argument("--out-jsonl", default=DEFAULT_OUT_JSONL, help="Download-ready source JSONL output path.")
    parser.add_argument("--out-csv", default=DEFAULT_OUT_CSV, help="Candidate CSV output path.")
    parser.add_argument("--min-score", type=float, default=0.25, help="Minimum total score to write.")
    parser.add_argument(
        "--download-ready-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write only candidates suitable for tools/download_public_sources.py to JSONL.",
    )
    parser.add_argument("--include-low-score", action="store_true", help="Write low-value candidates too.")
    parser.add_argument("--limit-per-page", type=int, default=80, help="Maximum candidates to keep from each page.")
    parser.add_argument("--timeout", type=int, default=45, help="Network timeout in seconds.")
    parser.add_argument("--delay", type=float, default=0.5, help="Delay between page requests.")
    parser.add_argument("--user-agent", default=DEFAULT_USER_AGENT, help="HTTP User-Agent.")
    args = parser.parse_args()

    sources = load_landing_sources(Path(args.landing_sources)) if args.landing_sources else builtin_landing_sources()
    for index, url in enumerate(args.landing_url, start=1):
        sources.append(
            LandingSource(
                source_id=f"cli_landing_{index}",
                vendor=infer_vendor(url),
                url=url,
                title=url,
                download_kind=infer_download_kind(url),
                source_type="cli_landing",
                knowledge_layer="candidate",
            )
        )

    candidates: list[Candidate] = []
    for index, source in enumerate(sources, start=1):
        print(f"[{index}/{len(sources)}] {source.source_id}")
        if source.download_kind == "pdf":
            candidates.append(
                score_candidate(
                    url=source.url,
                    title=source.title,
                    vendor=source.vendor,
                    source_id=source.source_id,
                    source_page=source.url,
                    source_type="vendor_pdf_candidate",
                    knowledge_layer=source.knowledge_layer or "vendor_manual_protocol",
                )
            )
            continue
        try:
            html_text = fetch_text(source.url, args.timeout, args.user_agent)
        except Exception as error:
            candidates.append(failed_candidate(source, str(error)))
            continue
        page_candidates = discover_from_html(
            html_text,
            page_url=source.url,
            vendor=source.vendor,
            source_id=source.source_id,
            min_score=args.min_score,
            include_low_score=args.include_low_score,
        )
        candidates.extend(page_candidates[: args.limit_per_page])
        if args.delay > 0:
            time.sleep(args.delay)

    if not args.skip_search:
        queries = load_queries(Path(args.queries)) + args.query
        for index, query in enumerate(queries, start=1):
            print(f"[search {index}/{len(queries)}] {query}")
            try:
                search_html = fetch_text(search_url(query), args.timeout, args.user_agent)
            except Exception as error:
                candidates.append(search_failed_candidate(query, str(error)))
                continue
            search_candidates = discover_from_html(
                search_html,
                page_url=search_url(query),
                vendor="",
                source_id=f"search_{short_hash(query)}",
                min_score=args.min_score,
                include_low_score=args.include_low_score,
            )[: args.limit_per_page]
            if search_candidates:
                candidates.extend(search_candidates)
            else:
                candidates.append(search_review_candidate(query, "No external result links extracted from search page."))
            if args.delay > 0:
                time.sleep(args.delay)

    candidates = dedupe_candidates(candidates)
    if not args.include_low_score:
        candidates = [
            item
            for item in candidates
            if item.total_score >= args.min_score or item.status in {"discovery_failed", "needs_manual_search_review"}
        ]
    candidates.sort(key=lambda item: (item.total_score, item.downloadability_score), reverse=True)
    write_outputs(candidates, Path(args.out_jsonl), Path(args.out_csv), download_ready_only=args.download_ready_only)

    actions = {}
    for item in candidates:
        actions[item.recommended_action] = actions.get(item.recommended_action, 0) + 1
    print(f"Candidates: {len(candidates)}")
    print(f"Actions: {actions}")
    print(f"JSONL: {args.out_jsonl}")
    print(f"CSV: {args.out_csv}")


def load_landing_sources(path: Path) -> list[LandingSource]:
    if not path.exists():
        return []
    sources = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            url = str(item.get("url", "")).strip()
            if not url:
                continue
            download_kind = str(item.get("download_kind") or infer_download_kind(url)).lower()
            source_type = str(item.get("source_type") or item.get("source_family") or "")
            if download_kind not in {"html", "pdf"}:
                continue
            sources.append(
                LandingSource(
                    source_id=str(item.get("source_id") or item.get("id") or f"source_{line_number}"),
                    vendor=str(item.get("vendor") or infer_vendor(url)),
                    url=url,
                    title=str(item.get("title", "")),
                    download_kind=download_kind,
                    source_type=source_type,
                    knowledge_layer=str(item.get("knowledge_layer") or item.get("suggested_layer") or ""),
                )
            )
    return sources


def builtin_landing_sources() -> list[LandingSource]:
    return [
        LandingSource(
            source_id=item["source_id"],
            vendor=item["vendor"],
            url=item["url"],
            title=item["title"],
            download_kind=item["download_kind"],
            source_type=item["source_type"],
            knowledge_layer=item["knowledge_layer"],
        )
        for item in BUILTIN_LANDING_URLS
    ]


def load_queries(path: Path) -> list[str]:
    if not path.exists():
        return []
    queries = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line and not line.startswith("#"):
                queries.append(line)
    return queries


def discover_from_html(
    html_text: str,
    page_url: str,
    vendor: str,
    source_id: str,
    min_score: float,
    include_low_score: bool,
) -> list[Candidate]:
    extractor = LinkExtractor()
    extractor.feed(html_text)
    candidates = []
    for link in extractor.links:
        href = normalize_url(link["href"], page_url)
        if not href:
            continue
        title = clean_text(link.get("text") or link.get("title") or href)
        candidate = score_candidate(
            url=href,
            title=title,
            vendor=vendor,
            source_id=f"{source_id}_{short_hash(href)}",
            source_page=page_url,
        )
        if include_low_score or candidate.total_score >= min_score:
            candidates.append(candidate)
    return dedupe_candidates(candidates)


def score_candidate(
    url: str,
    title: str,
    vendor: str,
    source_id: str,
    source_page: str,
    source_type: str = "",
    knowledge_layer: str = "",
) -> Candidate:
    text = normalize_score_text(f"{title} {url}")
    matched_terms = [term for term in HIGH_VALUE_TERMS if term in text]
    relevance_score = clamp(sum(HIGH_VALUE_TERMS[term] for term in matched_terms), 0.0, 1.0)
    protocol_score = term_score(text, PROTOCOL_TERMS, 0.18)
    troubleshooting_score = term_score(text, TROUBLESHOOTING_TERMS, 0.18)
    vendor_manual_score = term_score(text, VENDOR_MANUAL_TERMS, 0.18)
    downloadability_score = downloadability(url)
    risk_score = clamp(sum(weight for term, weight in LOW_VALUE_TERMS.items() if term in text), 0.0, 1.0)
    total_score = clamp(
        0.42 * relevance_score
        + 0.16 * protocol_score
        + 0.18 * troubleshooting_score
        + 0.14 * vendor_manual_score
        + 0.20 * downloadability_score
        - 0.35 * risk_score,
        0.0,
        1.0,
    )
    action = recommended_action(total_score, downloadability_score, risk_score)
    kind = infer_download_kind(url)
    inferred_source_type = source_type or ("vendor_pdf_candidate" if kind == "pdf" else "public_html_candidate")
    inferred_vendor = vendor or infer_vendor(url)
    inferred_layer = knowledge_layer or ("vendor_manual_protocol" if inferred_vendor and inferred_vendor != "OpenWetWare" else "open_protocol")
    return Candidate(
        source_id=source_id,
        vendor=inferred_vendor,
        url=url,
        title=title,
        download_kind=kind,
        source_type=inferred_source_type,
        knowledge_layer=inferred_layer,
        status="candidate",
        relevance_score=round(relevance_score, 4),
        protocol_score=round(protocol_score, 4),
        troubleshooting_score=round(troubleshooting_score, 4),
        vendor_manual_score=round(vendor_manual_score, 4),
        downloadability_score=round(downloadability_score, 4),
        risk_score=round(risk_score, 4),
        total_score=round(total_score, 4),
        recommended_action=action,
        matched_terms=[canonical_term(term) for term in matched_terms],
        source_page=source_page,
        notes="Heuristic score from URL and link text.",
    )


def failed_candidate(source: LandingSource, error: str) -> Candidate:
    return Candidate(
        source_id=source.source_id,
        vendor=source.vendor,
        url=source.url,
        title=source.title,
        download_kind=source.download_kind or infer_download_kind(source.url),
        source_type=source.source_type,
        knowledge_layer=source.knowledge_layer,
        status="discovery_failed",
        relevance_score=0.0,
        protocol_score=0.0,
        troubleshooting_score=0.0,
        vendor_manual_score=0.0,
        downloadability_score=downloadability(source.url),
        risk_score=0.0,
        total_score=0.0,
        recommended_action="manual_review",
        matched_terms=[],
        source_page=source.url,
        notes=error,
    )


def search_failed_candidate(query: str, error: str) -> Candidate:
    url = search_url(query)
    return Candidate(
        source_id=f"search_{short_hash(query)}",
        vendor="",
        url=url,
        title=query,
        download_kind="html",
        source_type="search_result_page",
        knowledge_layer="candidate_discovery",
        status="discovery_failed",
        relevance_score=0.0,
        protocol_score=0.0,
        troubleshooting_score=0.0,
        vendor_manual_score=0.0,
        downloadability_score=0.0,
        risk_score=0.0,
        total_score=0.0,
        recommended_action="manual_review",
        matched_terms=[],
        source_page=url,
        notes=error,
    )


def search_review_candidate(query: str, note: str) -> Candidate:
    url = search_url(query)
    return Candidate(
        source_id=f"search_review_{short_hash(query)}",
        vendor="",
        url=url,
        title=query,
        download_kind="html",
        source_type="search_review_url",
        knowledge_layer="candidate_discovery",
        status="needs_manual_search_review",
        relevance_score=0.0,
        protocol_score=0.0,
        troubleshooting_score=0.0,
        vendor_manual_score=0.0,
        downloadability_score=0.0,
        risk_score=0.0,
        total_score=0.0,
        recommended_action="manual_review",
        matched_terms=[],
        source_page=url,
        notes=note,
    )


def fetch_text(url: str, timeout: int, user_agent: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": user_agent, "Accept": "text/html,*/*;q=0.5"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read(5_000_000)
            content_type = response.headers.get("Content-Type", "")
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"HTTP {error.code}") from error
    except urllib.error.URLError as error:
        raise RuntimeError(str(error)) from error
    except (TimeoutError, socket.timeout) as error:
        raise RuntimeError(f"timeout: {error}") from error
    encoding = "utf-8"
    match = re.search(r"charset=([^;\s]+)", content_type, flags=re.I)
    if match:
        encoding = match.group(1)
    return body.decode(encoding, errors="replace")


def write_outputs(
    candidates: Iterable[Candidate],
    jsonl_path: Path,
    csv_path: Path,
    download_ready_only: bool = False,
) -> None:
    rows = list(candidates)
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    jsonl_rows = [candidate for candidate in rows if is_download_ready(candidate)] if download_ready_only else rows
    with jsonl_path.open("w", encoding="utf-8") as file:
        for candidate in jsonl_rows:
            file.write(json.dumps(download_source_row(candidate), ensure_ascii=False) + "\n")
    fields = list(asdict(Candidate(source_id="", vendor="", url="", title="", download_kind="", source_type="", knowledge_layer="", status="", relevance_score=0.0, protocol_score=0.0, troubleshooting_score=0.0, vendor_manual_score=0.0, downloadability_score=0.0, risk_score=0.0, total_score=0.0, recommended_action="")).keys())
    with csv_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for candidate in rows:
            row = asdict(candidate)
            row["matched_terms"] = "|".join(candidate.matched_terms)
            writer.writerow(row)


def is_download_ready(candidate: Candidate) -> bool:
    return (
        candidate.url.startswith(("http://", "https://"))
        and candidate.status == "candidate"
        and candidate.recommended_action in {"download_now", "manual_review"}
        and candidate.total_score >= 0.25
    )


def download_source_row(candidate: Candidate) -> dict:
    return {
        "source_id": candidate.source_id,
        "vendor": candidate.vendor,
        "source_type": candidate.source_type,
        "knowledge_layer": candidate.knowledge_layer,
        "status": candidate.recommended_action,
        "download_kind": candidate.download_kind,
        "url": candidate.url,
        "title": candidate.title,
        "priority": "high" if candidate.recommended_action == "download_now" else "medium",
        "license_note": "Public source candidate; verify page-specific terms before production ingest.",
        "notes": (
            f"discovery_score={candidate.total_score}; "
            f"action={candidate.recommended_action}; "
            f"matched_terms={','.join(candidate.matched_terms)}; "
            f"source_page={candidate.source_page}"
        ),
    }


def dedupe_candidates(candidates: Iterable[Candidate]) -> list[Candidate]:
    best: dict[str, Candidate] = {}
    for candidate in candidates:
        key = normalize_dedupe_url(candidate.url)
        previous = best.get(key)
        if previous is None or candidate.total_score > previous.total_score:
            best[key] = candidate
    return list(best.values())


def normalize_url(href: str, base_url: str) -> str:
    href = html.unescape(href).strip()
    if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
        return ""
    url = urllib.parse.urljoin(base_url, href)
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return ""
    if is_search_engine_noise(parsed.netloc, parsed.path):
        return ""
    return urllib.parse.urlunparse((parsed.scheme, parsed.netloc, parsed.path, "", parsed.query, ""))


def search_url(query: str) -> str:
    return "https://www.bing.com/search?" + urllib.parse.urlencode({"q": query})


def is_search_engine_noise(host: str, path: str) -> bool:
    host = host.lower()
    path = path.lower()
    if any(domain in host for domain in ("bing.com", "microsoft.com", "msn.com")):
        return True
    if path.startswith(("/search", "/images/search")):
        return True
    return False


def normalize_dedupe_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    return urllib.parse.urlunparse((parsed.scheme.lower(), parsed.netloc.lower(), parsed.path.rstrip("/"), "", parsed.query, ""))


def normalize_score_text(value: str) -> str:
    text = urllib.parse.unquote(value).lower()
    text = text.replace("_", " ").replace("-", " ")
    return re.sub(r"\s+", " ", text)


def clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(value or "")).strip()


def term_score(text: str, terms: set[str], unit: float) -> float:
    return clamp(sum(unit for term in terms if term in text), 0.0, 1.0)


def downloadability(url: str) -> float:
    path = urllib.parse.urlparse(url).path.lower()
    if path.endswith(".pdf"):
        return 1.0
    if any(token in path for token in ("download", "handbook", "manual", "guide", "protocol", "troubleshoot")):
        return 0.65
    return 0.35


def recommended_action(total_score: float, downloadability_score: float, risk_score: float) -> str:
    if risk_score >= 0.45 or total_score < 0.2:
        return "skip_low_value"
    if total_score >= 0.55 and downloadability_score >= 0.65:
        return "download_now"
    if total_score >= 0.3 and downloadability_score >= 0.95:
        return "download_now"
    if total_score >= 0.35:
        return "manual_review"
    if total_score >= 0.25 and downloadability_score >= 0.65:
        return "manual_review"
    return "skip_low_value"


def infer_download_kind(url: str) -> str:
    return "pdf" if urllib.parse.urlparse(url).path.lower().endswith(".pdf") else "html"


def infer_vendor(url: str) -> str:
    host = urllib.parse.urlparse(url).netloc.lower()
    if "thermofisher" in host:
        return "Thermo Fisher Scientific"
    if "openwetware" in host:
        return "OpenWetWare"
    if "bio-rad" in host:
        return "Bio-Rad"
    if "cytiva" in host:
        return "Cytiva"
    return host


def canonical_term(term: str) -> str:
    mapping = {"sds page": "SDS-PAGE", "sds-page": "SDS-PAGE", "native page": "native PAGE"}
    return mapping.get(term, term)


def short_hash(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()[:8]


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


if __name__ == "__main__":
    main()
