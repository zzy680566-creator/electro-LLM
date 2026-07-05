#!/usr/bin/env python3
"""Extract Thermo Fisher DocSupport FAQ records and prepare vendor FAQ chunks.

The tool keeps raw FAQ records, writes a review CSV with rule-based labels, and
exports keep/review records as JSONL chunks for the vendor_faq knowledge layer.
It intentionally uses only the Python standard library so it can run inside the
project conda environment without extra dependencies.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import re
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterable


DEFAULT_SEARCH_URL = "https://www.thermofisher.cn/search/results"
DEFAULT_RAW_OUT = "data/raw/test/thermofisher_docsupport_electrophoresis_faq_raw.jsonl"
DEFAULT_REVIEW_CSV = "data/raw/test/thermofisher_docsupport_electrophoresis_faq_review.csv"
DEFAULT_CHUNKS_OUT = "data/processed/thermofisher_docsupport_electrophoresis_faq_chunks.jsonl"
DEFAULT_USER_AGENT = "electrophoresis-rag-thermofisher-faq-extractor/0.1"
DEFAULT_RESULT_FILTER = "document.result_type_s:Product FAQs"

ELECTROPHORESIS_TERMS = {
    "电泳",
    "凝胶",
    "条带",
    "拖尾",
    "弥散",
    "背景",
    "无条带",
    "没有条带",
    "分辨率",
    "迁移",
    "转膜",
    "印迹",
    "上样",
    "缓冲液",
    "电压",
    "电流",
    "染色",
    "琼脂糖",
    "聚丙烯酰胺",
    "核酸",
    "蛋白",
    "dna",
    "rna",
    "sds-page",
    "page",
    "agarose",
    "western",
    "northern",
    "southern",
    "e-gel",
    "tbe",
    "tae",
}

TROUBLESHOOTING_TERMS = {
    "怎么办",
    "原因",
    "为什么",
    "排查",
    "解决",
    "处理",
    "失败",
    "异常",
    "不工作",
    "不亮",
    "红灯",
    "蜂鸣",
    "没有信号",
    "弱",
    "高背景",
    "拖尾",
    "弥散",
    "模糊",
    "降解",
    "污染",
    "troubleshoot",
    "problem",
    "issue",
    "smear",
    "tailing",
    "weak signal",
    "high background",
    "no band",
}

PRODUCT_COMMERCE_TERMS = {
    "货号",
    "报价",
    "价格",
    "多少钱",
    "库存",
    "订购",
    "购买",
    "包装规格",
    "规格",
    "替代产品",
    "兼容耗材",
    "配件",
    "发票",
    "运输",
    "保质期",
    "有效期",
    "coa",
    "sds",
    "证书",
    "说明书下载",
    "维修报价",
    "促销",
    "quote",
    "price",
    "catalog",
    "cat. no",
    "cat no",
    "order",
    "stock",
    "availability",
}

PRODUCT_NAME_TERMS = {
    "e-gel",
    "ibase",
    "powerbase",
    "safe imager",
    "novex",
    "nupage",
    "powerpac",
    "invitrogen",
    "thermo",
    "applied biosystems",
}

LOW_VALUE_URL_PARTS = {
    "/shop/",
    "/cart",
    "/checkout",
    "/order",
    "/auth/",
    "/login",
    "/register",
    "/cn/zh/home.html",
}

MARKETING_OR_CATEGORY_URL_PARTS = {
    "/vertical-market-solutions/",
    "/search/browse/category/",
    "/home/life-science/protein-biology.html",
    "/home/life-science/rnai.html",
    "/home/life-science/cloning/",
    "/home/life-science/pcr/",
}


@dataclass(frozen=True)
class SearchResult:
    source_page: str
    faq_url: str
    title: str
    snippet: str
    query: str
    result_page: int


@dataclass(frozen=True)
class FaqDetail:
    url: str
    question: str
    answer: str
    title: str
    snippet: str = ""
    breadcrumbs: list[str] = field(default_factory=list)
    source_page: str = ""
    query: str = ""
    result_page: int = 0
    fetch_error: str = ""


@dataclass(frozen=True)
class Classification:
    label: str
    score: float
    reasons: list[str]


class SearchBlockParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.blocks: list[dict] = []
        self._block_stack: list[str] = []
        self._current_block: dict | None = None
        self._current_anchor: dict | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {key.lower(): value or "" for key, value in attrs}
        tag_l = tag.lower()
        if self._starts_result_block(tag_l, attr_map):
            if self._current_block is None:
                self._current_block = {"text_parts": [], "links": []}
                self._block_stack = [tag_l]
            else:
                self._block_stack.append(tag_l)
        elif self._current_block is not None:
            self._block_stack.append(tag_l)

        href = attr_map.get("href", "").strip()
        if href and self._current_block is not None:
            self._current_anchor = {"href": href, "text_parts": [], "title": attr_map.get("title", "")}

    def handle_data(self, data: str) -> None:
        text = clean_text(data)
        if not text:
            return
        if self._current_block is not None:
            self._current_block["text_parts"].append(text)
        if self._current_anchor is not None:
            self._current_anchor["text_parts"].append(text)

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        if tag_l == "a" and self._current_anchor is not None and self._current_block is not None:
            text = clean_text(" ".join(self._current_anchor["text_parts"]))
            title = clean_text(self._current_anchor["title"])
            self._current_block["links"].append(
                {
                    "href": self._current_anchor["href"],
                    "text": text or title,
                    "title": title,
                }
            )
            self._current_anchor = None

        if self._current_block is None or not self._block_stack:
            return
        if tag_l in self._block_stack:
            while self._block_stack:
                popped = self._block_stack.pop()
                if popped == tag_l:
                    break
        if not self._block_stack and self._current_block is not None:
            self.blocks.append(self._current_block)
            self._current_block = None

    @staticmethod
    def _starts_result_block(tag: str, attrs: dict[str, str]) -> bool:
        if tag == "article":
            return True
        if tag not in {"div", "li", "section"}:
            return False
        marker = " ".join([attrs.get("class", ""), attrs.get("id", ""), attrs.get("data-testid", "")]).lower()
        return any(term in marker for term in ("result", "faq", "docsupport"))


class DetailTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.title_parts: list[str] = []
        self.h1_parts: list[str] = []
        self.text_parts: list[str] = []
        self.answer_parts: list[str] = []
        self.breadcrumbs: list[str] = []
        self._tag_stack: list[str] = []
        self._in_title = False
        self._in_h1 = False
        self._answer_depth = 0
        self._breadcrumb_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_l = tag.lower()
        attr_map = {key.lower(): value or "" for key, value in attrs}
        self._tag_stack.append(tag_l)
        if tag_l == "title":
            self._in_title = True
        if tag_l == "h1":
            self._in_h1 = True
        marker = " ".join([attr_map.get("class", ""), attr_map.get("id", ""), attr_map.get("aria-label", "")]).lower()
        if any(term in marker for term in ("answer", "faq-answer", "content", "main-content", "article-body")):
            self._answer_depth += 1
        if any(term in marker for term in ("breadcrumb", "breadcrumbs")):
            self._breadcrumb_depth += 1

    def handle_data(self, data: str) -> None:
        if any(tag in {"script", "style", "noscript"} for tag in self._tag_stack):
            return
        text = clean_text(data)
        if not text:
            return
        if self._in_title:
            self.title_parts.append(text)
        if self._in_h1:
            self.h1_parts.append(text)
        if self._answer_depth:
            self.answer_parts.append(text)
        if self._breadcrumb_depth and text not in {">", "/"}:
            self.breadcrumbs.append(text)
        if self._tag_stack and self._tag_stack[-1] not in {"script", "style", "noscript"}:
            self.text_parts.append(text)

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        if tag_l == "title":
            self._in_title = False
        if tag_l == "h1":
            self._in_h1 = False
        if self._answer_depth and tag_l in {"div", "section", "article", "main"}:
            self._answer_depth -= 1
        if self._breadcrumb_depth and tag_l in {"nav", "ol", "ul", "div"}:
            self._breadcrumb_depth -= 1
        if tag_l in self._tag_stack:
            while self._tag_stack:
                popped = self._tag_stack.pop()
                if popped == tag_l:
                    break


class RenderedFaqCardParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.cards: list[dict] = []
        self._card_stack: list[str] = []
        self._current_card: dict | None = None
        self._current_link: dict | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_l = tag.lower()
        attr_map = {key.lower(): value or "" for key, value in attrs}
        if self._starts_card(tag_l, attr_map):
            if self._current_card is None:
                self._current_card = {"parts": [], "links": []}
                self._card_stack = [tag_l]
            else:
                self._card_stack.append(tag_l)
        elif self._current_card is not None:
            self._card_stack.append(tag_l)

        href = attr_map.get("href", "").strip()
        if href and self._current_card is not None:
            self._current_link = {"href": href, "parts": []}

    def handle_data(self, data: str) -> None:
        text = clean_text(data)
        if not text or self._current_card is None:
            return
        self._current_card["parts"].append(text)
        if self._current_link is not None:
            self._current_link["parts"].append(text)

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        if tag_l == "a" and self._current_link is not None and self._current_card is not None:
            self._current_link["text"] = clean_text(" ".join(self._current_link["parts"]))
            self._current_card["links"].append(self._current_link)
            self._current_link = None

        if self._current_card is None or not self._card_stack:
            return
        if tag_l in self._card_stack:
            while self._card_stack:
                popped = self._card_stack.pop()
                if popped == tag_l:
                    break
        if not self._card_stack and self._current_card is not None:
            self.cards.append(self._current_card)
            self._current_card = None

    @staticmethod
    def _starts_card(tag: str, attrs: dict[str, str]) -> bool:
        marker = " ".join([attrs.get("class", ""), attrs.get("id", ""), attrs.get("data-testid", "")]).lower()
        if tag == "article":
            return any(term in marker for term in ("result", "faq", "docsupport"))
        if tag not in {"div", "li", "section"}:
            return False
        return any(
            term in marker
            for term in (
                "doc-support-search-card",
                "doc-support-result-card",
                "search-result-card",
                "faq-card",
            )
        )


def main() -> None:
    args = parse_args()
    search_urls = args.search_url or [
        build_thermofisher_search_url(args.query, page, args.results_per_page, args.result_filter)
        for page in range(args.start_page, args.end_page + 1)
    ]
    labels = {label.strip() for label in args.keep_labels.split(",") if label.strip()}
    stats = run_extraction(
        search_urls=search_urls,
        query=args.query,
        raw_out=Path(args.raw_out),
        review_csv=Path(args.review_csv),
        chunks_out=Path(args.chunks_out),
        keep_labels=labels,
        timeout=args.timeout,
        user_agent=args.user_agent,
        delay=args.delay,
        max_results=args.max_results,
        render_browser=args.render_browser,
        render_wait_ms=args.render_wait_ms,
        use_api=not args.no_api,
    )
    print(
        "Extraction complete: "
        f"search_pages={stats['search_pages']} raw_records={stats['raw_records']} "
        f"chunks={stats['chunks']} review_csv={args.review_csv}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract Thermo Fisher DocSupport FAQ records for RAG.")
    parser.add_argument("--query", default="电泳", help="Search query used to build Thermo Fisher search URLs.")
    parser.add_argument("--start-page", type=int, default=1, help="First search result page to fetch.")
    parser.add_argument("--end-page", type=int, default=3, help="Last search result page to fetch.")
    parser.add_argument("--results-per-page", type=int, default=15, help="Thermo Fisher resultsPerPage value.")
    parser.add_argument(
        "--result-filter",
        default=DEFAULT_RESULT_FILTER,
        help="Thermo Fisher DocSupport filter for generated URLs. Use an empty string to disable.",
    )
    parser.add_argument(
        "--search-url",
        action="append",
        default=[],
        help="Explicit search result URL. May be repeated; overrides generated query/page URLs.",
    )
    parser.add_argument("--raw-out", default=DEFAULT_RAW_OUT, help="Raw FAQ JSONL output.")
    parser.add_argument("--review-csv", default=DEFAULT_REVIEW_CSV, help="Review CSV output.")
    parser.add_argument("--chunks-out", default=DEFAULT_CHUNKS_OUT, help="Filtered RAG chunks JSONL output.")
    parser.add_argument(
        "--keep-labels",
        default="keep",
        help="Comma-separated classification labels exported to chunks JSONL, e.g. keep,review.",
    )
    parser.add_argument("--timeout", type=int, default=45, help="Network timeout in seconds.")
    parser.add_argument("--delay", type=float, default=0.5, help="Delay between requests in seconds.")
    parser.add_argument("--max-results", type=int, default=0, help="Maximum FAQ result URLs to process. 0 means no limit.")
    parser.add_argument(
        "--render-browser",
        action="store_true",
        help="Use Playwright to render search pages and click visible Answer controls before extraction.",
    )
    parser.add_argument(
        "--no-api",
        action="store_true",
        help="Disable Thermo Fisher DocSupport JSON API extraction and use rendered/static HTML instead.",
    )
    parser.add_argument("--render-wait-ms", type=int, default=3000, help="Extra browser wait after page load/clicks.")
    parser.add_argument("--user-agent", default=DEFAULT_USER_AGENT, help="HTTP User-Agent.")
    return parser.parse_args()


def build_thermofisher_search_url(
    query: str,
    page: int,
    results_per_page: int = 15,
    result_filter: str = DEFAULT_RESULT_FILTER,
) -> str:
    params = {
        "query": query,
        "persona": "DocSupport",
        "refinementAction": "true",
        "personaClicked": "true",
        "resultPage": str(page),
        "resultsPerPage": str(results_per_page),
    }
    if result_filter:
        params["filter"] = result_filter
    return f"{DEFAULT_SEARCH_URL}?{urllib.parse.urlencode(params)}"


def thermofisher_docsupport_api_url(search_url: str) -> str:
    parsed = urllib.parse.urlparse(search_url)
    if parsed.scheme not in {"http", "https"}:
        return ""
    if "thermofisher.cn" not in parsed.netloc.lower():
        return ""
    if not parsed.path.startswith("/search/results"):
        return ""

    query_params = urllib.parse.parse_qs(parsed.query)
    if query_params.get("persona", ["DocSupport"])[0] != "DocSupport":
        return ""
    if not query_params.get("query"):
        return ""

    api_params = {
        "countryCode": query_params.get("countryCode", ["cn"])[0],
        "language": query_params.get("language", ["zh"])[0],
        "query": query_params["query"][0],
        "persona": "DocSupport",
        "refinementAction": query_params.get("refinementAction", ["true"])[0],
        "personaClicked": query_params.get("personaClicked", ["true"])[0],
        "resultPage": query_params.get("resultPage", ["1"])[0],
        "resultsPerPage": query_params.get("resultsPerPage", ["15"])[0],
    }
    for optional_key in ("filter", "pnids", "enableRightRails"):
        if query_params.get(optional_key):
            api_params[optional_key] = query_params[optional_key][0]

    return urllib.parse.urlunparse(
        (
            parsed.scheme,
            parsed.netloc,
            "/api/search/keyword/docsupport",
            "",
            urllib.parse.urlencode(api_params),
            "",
        )
    )


def fetch_doc_support_api_details(
    search_url: str,
    *,
    timeout: int,
    user_agent: str,
    query: str,
    result_page: int,
) -> list[FaqDetail]:
    api_url = thermofisher_docsupport_api_url(search_url)
    if not api_url:
        return []
    payload = json.loads(fetch_text(api_url, timeout=timeout, user_agent=user_agent))
    return extract_doc_support_api_details(payload, page_url=search_url, query=query, result_page=result_page)


def extract_doc_support_api_details(
    payload: dict,
    *,
    page_url: str,
    query: str,
    result_page: int,
) -> list[FaqDetail]:
    details: list[FaqDetail] = []
    for row in payload.get("docSupportResults") or []:
        card_type = clean_text(row.get("cardType"))
        label = clean_text(row.get("label"))
        if card_type != "FAQ" and "faq" not in label.lower():
            continue
        question = clean_text(row.get("question") or row.get("title"))
        answer = html_to_text(row.get("answer") or "")
        if not question:
            continue
        answer_id = clean_text(row.get("answerId") or row.get("recordId") or f"product-faq-{len(details) + 1}")
        details.append(
            FaqDetail(
                url=f"{page_url}#{answer_id}",
                question=question,
                answer=answer,
                title=question,
                snippet=answer[:300],
                breadcrumbs=[label] if label else [],
                source_page=page_url,
                query=query,
                result_page=result_page,
            )
        )
    return details


def run_extraction(
    *,
    search_urls: list[str],
    query: str,
    raw_out: Path,
    review_csv: Path,
    chunks_out: Path,
    keep_labels: set[str],
    timeout: int,
    user_agent: str,
    delay: float = 0.0,
    max_results: int = 0,
    render_browser: bool = False,
    render_wait_ms: int = 3000,
    use_api: bool = True,
) -> dict[str, int]:
    raw_records: list[dict] = []
    review_rows: list[dict] = []
    chunks: list[dict] = []
    seen_records: set[str] = set()

    for page_index, search_url in enumerate(search_urls, start=1):
        if use_api and not render_browser:
            try:
                api_details = fetch_doc_support_api_details(
                    search_url,
                    timeout=timeout,
                    user_agent=user_agent,
                    query=query,
                    result_page=page_index,
                )
            except Exception:
                api_details = []
            if api_details:
                for detail in api_details:
                    record_key = faq_dedupe_key(detail)
                    if record_key in seen_records:
                        continue
                    seen_records.add(record_key)
                    classification = classify_faq(detail)
                    raw_records.append(raw_record(detail, classification))
                    review_rows.append(review_row(detail, classification))
                    if classification.label in keep_labels and has_usable_answer(detail):
                        chunks.append(make_chunk(detail, classification, index=len(chunks) + 1))
                    if max_results and len(raw_records) >= max_results:
                        break
                if max_results and len(raw_records) >= max_results:
                    break
                continue

        search_html = (
            fetch_rendered_html(search_url, wait_ms=render_wait_ms)
            if render_browser
            else fetch_text(search_url, timeout=timeout, user_agent=user_agent)
        )
        rendered_details = extract_rendered_product_faq_details(
            search_html,
            page_url=search_url,
            query=query,
            result_page=page_index,
        )
        if rendered_details:
            for detail in rendered_details:
                record_key = faq_dedupe_key(detail)
                if record_key in seen_records:
                    continue
                seen_records.add(record_key)
                classification = classify_faq(detail)
                raw_records.append(raw_record(detail, classification))
                review_rows.append(review_row(detail, classification))
                if classification.label in keep_labels and has_usable_answer(detail):
                    chunks.append(make_chunk(detail, classification, index=len(chunks) + 1))
                if max_results and len(raw_records) >= max_results:
                    break
            if max_results and len(raw_records) >= max_results:
                break
            continue
        results = extract_search_results(search_html, page_url=search_url, query=query, result_page=page_index)
        for result in results:
            if result.faq_url in seen_records:
                continue
            seen_records.add(result.faq_url)
            try:
                detail_html = fetch_text(result.faq_url, timeout=timeout, user_agent=user_agent)
                detail = extract_faq_detail(
                    detail_html,
                    url=result.faq_url,
                    fallback_title=result.title,
                    fallback_snippet=result.snippet,
                    source_page=result.source_page,
                    query=result.query,
                    result_page=result.result_page,
                )
            except Exception as exc:  # noqa: BLE001 - keep the batch reviewable when a page is slow.
                detail = fallback_detail_from_search_result(result, fetch_error=f"{type(exc).__name__}: {exc}")
            classification = classify_faq(detail)
            raw_records.append(raw_record(detail, classification))
            review_rows.append(review_row(detail, classification))
            if classification.label in keep_labels and has_usable_answer(detail):
                chunks.append(make_chunk(detail, classification, index=len(chunks) + 1))
            if delay:
                time.sleep(delay)
            if max_results and len(raw_records) >= max_results:
                break
        if max_results and len(raw_records) >= max_results:
            break

    write_jsonl(raw_records, raw_out)
    write_review_csv(review_rows, review_csv)
    write_jsonl(chunks, chunks_out)
    return {
        "search_pages": len(search_urls),
        "raw_records": len(raw_records),
        "chunks": len(chunks),
    }


def faq_dedupe_key(detail: FaqDetail) -> str:
    parsed = urllib.parse.urlparse(detail.url)
    if parsed.fragment and not parsed.fragment.startswith("product-faq-"):
        return f"answer:{parsed.fragment}"
    return detail.url


def extract_search_results(html_text: str, *, page_url: str, query: str, result_page: int) -> list[SearchResult]:
    parser = SearchBlockParser()
    parser.feed(html_text)
    blocks = parser.blocks
    results: list[SearchResult] = []
    seen_urls: set[str] = set()
    for block in blocks:
        block_text = clean_text(" ".join(block.get("text_parts", [])))
        for link in block.get("links", []):
            href = str(link.get("href", "")).strip()
            title = clean_text(str(link.get("text") or link.get("title") or ""))
            url = urllib.parse.urljoin(page_url, html.unescape(href))
            if not is_candidate_faq_url(url, title, block_text):
                continue
            snippet = clean_snippet(block_text, title)
            if url in seen_urls:
                continue
            seen_urls.add(url)
            results.append(
                SearchResult(
                    source_page=page_url,
                    faq_url=url,
                    title=title,
                    snippet=snippet,
                    query=query,
                    result_page=result_page,
                )
            )
    if not results:
        for link in extract_all_links(html_text):
            href = str(link.get("href", "")).strip()
            title = clean_text(str(link.get("text") or link.get("title") or ""))
            snippet = clean_text(str(link.get("snippet") or ""))
            url = urllib.parse.urljoin(page_url, html.unescape(href))
            title_match_text = normalize_for_matching(f"{url} {title}")
            title_is_faqish = any(term in title_match_text for term in ("faq", "faqs", "docsupport", "support"))
            title_has_problem_signal = bool(matched_terms(title_match_text, TROUBLESHOOTING_TERMS))
            if not (title_is_faqish or title_has_problem_signal):
                continue
            if not title or not is_candidate_faq_url(url, title, title):
                continue
            if url in seen_urls:
                continue
            seen_urls.add(url)
            results.append(
                SearchResult(
                    source_page=page_url,
                    faq_url=url,
                    title=title or url,
                    snippet=snippet,
                    query=query,
                    result_page=result_page,
                )
            )
    if not results:
        for link in extract_embedded_result_links(html_text):
            href = str(link.get("href", "")).strip()
            title = clean_text(str(link.get("text") or link.get("title") or ""))
            snippet = clean_text(str(link.get("snippet") or ""))
            url = urllib.parse.urljoin(page_url, html.unescape(href))
            if not is_candidate_faq_url(url, title, snippet):
                continue
            if url in seen_urls:
                continue
            seen_urls.add(url)
            results.append(
                SearchResult(
                    source_page=page_url,
                    faq_url=url,
                    title=title or url,
                    snippet=snippet,
                    query=query,
                    result_page=result_page,
                )
            )
    return results


def extract_rendered_product_faq_details(
    html_text: str,
    *,
    page_url: str,
    query: str,
    result_page: int,
) -> list[FaqDetail]:
    segmented = extract_doc_support_card_segments(html_text)
    if segmented:
        details: list[FaqDetail] = []
        for segment in segmented:
            parser = DetailTextParser()
            parser.feed(segment)
            parts = [clean_text(part) for part in parser.text_parts if clean_text(part)]
            detail = detail_from_rendered_card_parts(
                parts,
                page_url=page_url,
                query=query,
                result_page=result_page,
                fallback_index=len(details) + 1,
                doc_id=first_attr_value(segment, "data-doc_id"),
            )
            if detail is not None:
                details.append(detail)
        return details

    parser = RenderedFaqCardParser()
    parser.feed(html_text)
    details: list[FaqDetail] = []
    for index, card in enumerate(parser.cards, start=1):
        parts = [clean_text(part) for part in card.get("parts", []) if clean_text(part)]
        links = card.get("links", [])
        link_url = first_non_placeholder_link(links, page_url)
        detail = detail_from_rendered_card_parts(
            parts,
            page_url=page_url,
            query=query,
            result_page=result_page,
            fallback_index=len(details) + 1,
            url_override=link_url,
        )
        if detail is not None:
            details.append(detail)
    return details


def extract_doc_support_card_segments(html_text: str) -> list[str]:
    pattern = re.compile(
        r"""<div\b(?=[^>]*\bclass=["'][^"']*\bdoc-support-search-card\b[^"']*["'])[^>]*>""",
        re.IGNORECASE,
    )
    starts = [match.start() for match in pattern.finditer(html_text)]
    segments: list[str] = []
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else len(html_text)
        segments.append(html_text[start:end])
    return segments


def detail_from_rendered_card_parts(
    parts: list[str],
    *,
    page_url: str,
    query: str,
    result_page: int,
    fallback_index: int,
    doc_id: str = "",
    url_override: str = "",
) -> FaqDetail | None:
    lower_blob = normalize_for_matching(" ".join(parts))
    if "product faq" not in lower_blob or "answer" not in lower_blob:
        return None
    question = rendered_card_question(parts)
    answer = rendered_card_answer(parts)
    if not question:
        return None
    anchor = doc_id or f"product-faq-{fallback_index}"
    url = url_override or f"{page_url}#{anchor}"
    return FaqDetail(
        url=url,
        question=question,
        answer=answer,
        title=question,
        snippet=answer[:300],
        source_page=page_url,
        query=query,
        result_page=result_page,
    )


def first_attr_value(html_text: str, attr_name: str) -> str:
    pattern = re.compile(rf"""{re.escape(attr_name)}=["'](?P<value>[^"']+)["']""", re.IGNORECASE)
    match = pattern.search(html_text)
    return clean_text(match.group("value")) if match else ""


def rendered_card_question(parts: list[str]) -> str:
    for part in parts:
        lower = normalize_for_matching(part)
        if lower in {"answer", "product faq"}:
            continue
        if lower.startswith("answer ") or lower.endswith(" product faq"):
            continue
        if "product faq" in lower:
            continue
        return part
    return ""


def rendered_card_answer(parts: list[str]) -> str:
    answer_parts: list[str] = []
    seen_answer = False
    for part in parts:
        lower = normalize_for_matching(part)
        if lower == "answer":
            seen_answer = True
            continue
        if lower == "product faq":
            break
        if not seen_answer:
            continue
        if "product faq" in lower:
            break
        answer_parts.append(part)
    return clean_text(" ".join(answer_parts))


def first_non_placeholder_link(links: list[dict], page_url: str) -> str:
    for link in links:
        href = str(link.get("href", "")).strip()
        if not href or href == "#" or href.lower().startswith("javascript:"):
            continue
        return urllib.parse.urljoin(page_url, href)
    return ""


def extract_faq_detail(
    html_text: str,
    *,
    url: str,
    fallback_title: str,
    fallback_snippet: str,
    source_page: str = "",
    query: str = "",
    result_page: int = 0,
    fetch_error: str = "",
) -> FaqDetail:
    parser = DetailTextParser()
    parser.feed(html_text)
    question = clean_text(" ".join(parser.h1_parts)) or clean_text(fallback_title)
    title = clean_text(" ".join(parser.title_parts)) or question
    answer = clean_text(" ".join(parser.answer_parts))
    if not answer:
        full_text = clean_text(" ".join(parser.text_parts))
        answer = remove_leading_question(full_text, question)
    if not answer:
        answer = clean_text(fallback_snippet)
    return FaqDetail(
        url=url,
        question=question or title or fallback_title,
        answer=answer,
        title=title or question or fallback_title,
        snippet=clean_text(fallback_snippet),
        breadcrumbs=dedupe_keep_order(parser.breadcrumbs),
        source_page=source_page,
        query=query,
        result_page=result_page,
        fetch_error=fetch_error,
    )


def fallback_detail_from_search_result(result: SearchResult, *, fetch_error: str) -> FaqDetail:
    return FaqDetail(
        url=result.faq_url,
        question=clean_text(result.title) or result.faq_url,
        answer=clean_text(result.snippet),
        title=clean_text(result.title) or result.faq_url,
        snippet=clean_text(result.snippet),
        source_page=result.source_page,
        query=result.query,
        result_page=result.result_page,
        fetch_error=fetch_error,
    )


def classify_faq(detail: FaqDetail) -> Classification:
    text = normalize_for_matching(f"{detail.question} {detail.answer} {detail.title} {' '.join(detail.breadcrumbs)}")
    url_l = detail.url.lower()
    electrophoresis_hits = matched_terms(text, ELECTROPHORESIS_TERMS)
    troubleshooting_hits = matched_terms(text, TROUBLESHOOTING_TERMS)
    commerce_hits = matched_terms(text, PRODUCT_COMMERCE_TERMS)
    product_hits = matched_terms(text, PRODUCT_NAME_TERMS)
    low_url = [part for part in LOW_VALUE_URL_PARTS if part in url_l]
    marketing_url = [part for part in MARKETING_OR_CATEGORY_URL_PARTS if part in url_l]
    question_like_title = is_question_like(detail.question)
    missing_answer = not has_usable_answer(detail)

    reasons: list[str] = []
    score = 0.0
    if electrophoresis_hits:
        score += min(0.45, 0.08 * len(electrophoresis_hits))
        reasons.append("electrophoresis_terms")
    if troubleshooting_hits:
        score += min(0.45, 0.09 * len(troubleshooting_hits))
        reasons.append("troubleshooting_terms")
    if product_hits:
        score += 0.04
        reasons.append("product_name_terms")
    if commerce_hits:
        score -= min(0.7, 0.12 * len(commerce_hits))
        reasons.append("commerce_terms")
    if low_url:
        score -= 0.45
        reasons.append("low_value_url")
    if marketing_url and not question_like_title:
        score -= 0.55
        reasons.append("marketing_or_category_url")
    if missing_answer:
        score -= 0.2
        reasons.append("missing_answer")

    if marketing_url and not question_like_title:
        label = "drop_product"
    elif commerce_hits and not troubleshooting_hits and len(commerce_hits) >= 2:
        label = "drop_product"
    elif low_url and not troubleshooting_hits:
        label = "drop_product"
    elif missing_answer:
        label = "review"
    elif troubleshooting_hits and electrophoresis_hits:
        label = "keep"
    elif electrophoresis_hits and not commerce_hits:
        label = "review"
    elif troubleshooting_hits and product_hits and not commerce_hits:
        label = "review"
    elif commerce_hits:
        label = "drop_product"
    else:
        label = "review"
        reasons.append("weak_signal_review")

    return Classification(label=label, score=round(max(score, 0.01), 4), reasons=dedupe_keep_order(reasons))


def has_usable_answer(detail: FaqDetail) -> bool:
    return bool(clean_text(detail.answer))


def is_question_like(text: str) -> bool:
    text_norm = normalize_for_matching(text)
    if "?" in text_norm or "？" in text_norm:
        return True
    return bool(matched_terms(text_norm, TROUBLESHOOTING_TERMS))


def make_chunk(detail: FaqDetail, classification: Classification, *, index: int) -> dict:
    chunk_id = f"thermofisher_docsupport_electrophoresis_faq:{index:06d}"
    topic_tags = infer_topic_tags(detail)
    intent_tags = ["troubleshooting"] if classification.label == "keep" else ["review"]
    return {
        "chunk_id": chunk_id,
        "record_id": "thermofisher_docsupport_electrophoresis_faq",
        "source": "vendor_faq",
        "title": "Thermo Fisher DocSupport 电泳 FAQ",
        "text": f"问题：{detail.question}\n回答：{detail.answer}",
        "metadata": {
            "source_type": "vendor_faq",
            "domain": "vendor_troubleshooting",
            "knowledge_layer": "vendor_faq",
            "ingest_pipeline": "mainline_candidate",
            "parser": "thermofisher_docsupport_search",
            "chunk_type": "troubleshooting",
            "vendor": "Thermo Fisher Scientific",
            "language": "zh-CN",
            "url": detail.url,
            "source_page": detail.source_page,
            "question": detail.question,
            "filter_label": classification.label,
            "filter_score": classification.score,
            "filter_reasons": classification.reasons,
            "breadcrumbs": detail.breadcrumbs,
            "query": detail.query,
            "result_page": detail.result_page,
            "topic_tags": topic_tags,
            "intent_tags": intent_tags,
        },
    }


def raw_record(detail: FaqDetail, classification: Classification) -> dict:
    row = asdict(detail)
    row["filter_label"] = classification.label
    row["filter_score"] = classification.score
    row["filter_reasons"] = classification.reasons
    return row


def review_row(detail: FaqDetail, classification: Classification) -> dict:
    return {
        "filter_label": classification.label,
        "filter_score": classification.score,
        "filter_reasons": ";".join(classification.reasons),
        "question": detail.question,
        "answer_preview": detail.answer[:220],
        "url": detail.url,
        "source_page": detail.source_page,
        "query": detail.query,
        "result_page": detail.result_page,
        "breadcrumbs": " > ".join(detail.breadcrumbs),
        "fetch_error": detail.fetch_error,
    }


def fetch_text(url: str, *, timeout: int, user_agent: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": user_agent})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read()
        encoding = response.headers.get_content_charset() or "utf-8"
    return raw.decode(encoding, errors="replace")


def fetch_rendered_html(url: str, *, wait_ms: int) -> str:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise RuntimeError(
            "Playwright is required for --render-browser. Install it in the electro-rag environment "
            "or run without --render-browser."
        ) from exc

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        try:
            page = browser.new_page()
            page.goto(url, wait_until="domcontentloaded", timeout=max(wait_ms, 1000) + 45000)
            if wait_ms:
                page.wait_for_timeout(wait_ms)
            click_answer_controls(page)
            if wait_ms:
                page.wait_for_timeout(min(wait_ms, 3000))
            return page.content()
        finally:
            browser.close()


def click_answer_controls(page) -> None:
    try:
        page.locator('[data-element_clicked="docsupport-faq-dropdown-button"]').evaluate_all(
            "(els) => els.forEach((el) => el.click())"
        )
    except Exception:
        pass
    controls = page.locator("text=Answer")
    count = min(controls.count(), 120)
    for index in range(count):
        control = controls.nth(index)
        try:
            if control.is_visible():
                control.click(timeout=1500)
        except Exception:
            continue


def is_candidate_faq_url(url: str, title: str, block_text: str) -> bool:
    url_l = url.lower()
    combined = normalize_for_matching(f"{url} {title} {block_text}")
    if any(part in url_l for part in LOW_VALUE_URL_PARTS):
        return False
    if "thermofisher" not in url_l and not url_l.startswith("file:"):
        return False
    if any(term in combined for term in ("faq", "faqs", "docsupport")):
        return True
    if "support" in combined and bool(matched_terms(combined, ELECTROPHORESIS_TERMS | TROUBLESHOOTING_TERMS)):
        return True
    return bool(matched_terms(combined, ELECTROPHORESIS_TERMS | TROUBLESHOOTING_TERMS))


def extract_all_links(html_text: str) -> list[dict[str, str]]:
    class LinkOnlyParser(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.links: list[dict[str, str]] = []
            self.current: dict[str, str] | None = None

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            if tag.lower() != "a":
                return
            attr_map = {key.lower(): value or "" for key, value in attrs}
            if attr_map.get("href"):
                self.current = {"href": attr_map["href"], "text": "", "title": attr_map.get("title", "")}

        def handle_data(self, data: str) -> None:
            if self.current is not None:
                self.current["text"] += data

        def handle_endtag(self, tag: str) -> None:
            if tag.lower() == "a" and self.current is not None:
                self.current["text"] = clean_text(self.current["text"])
                self.links.append(self.current)
                self.current = None

    parser = LinkOnlyParser()
    parser.feed(html_text)
    return parser.links


def extract_embedded_result_links(html_text: str) -> list[dict[str, str]]:
    links: list[dict[str, str]] = []
    url_pattern = re.compile(
        r"""["'](?P<url>(?:https?:)?//www\.thermofisher\.cn/[^"']+|/cn/zh/home/technical-resources/[^"']+)["']""",
        re.IGNORECASE,
    )
    for match in url_pattern.finditer(html_text):
        url = html.unescape(match.group("url")).replace("\\/", "/")
        context = html_text[max(0, match.start() - 600) : match.end() + 900]
        title = first_jsonish_value(context, ("title", "name", "question", "heading"))
        snippet = first_jsonish_value(context, ("description", "summary", "snippet", "answer"))
        links.append({"href": url, "text": title, "title": title, "snippet": snippet})
    return links


def first_jsonish_value(text: str, keys: Iterable[str]) -> str:
    for key in keys:
        pattern = re.compile(
            rf"""["']{re.escape(key)}["']\s*:\s*["'](?P<value>[^"']{{1,500}})["']""",
            re.IGNORECASE,
        )
        match = pattern.search(text)
        if match:
            return clean_text(match.group("value").replace("\\/", "/"))
    return ""


def html_to_text(html_text: str) -> str:
    parser = DetailTextParser()
    parser.feed(html_text)
    return clean_text(" ".join(parser.text_parts))


def clean_snippet(block_text: str, title: str) -> str:
    snippet = clean_text(block_text)
    title_clean = clean_text(title)
    if title_clean and snippet.startswith(title_clean):
        snippet = clean_text(snippet[len(title_clean) :])
    return snippet[:500]


def remove_leading_question(text: str, question: str) -> str:
    text = clean_text(text)
    question = clean_text(question)
    if question and text.startswith(question):
        text = clean_text(text[len(question) :])
    return text


def infer_topic_tags(detail: FaqDetail) -> list[str]:
    text = normalize_for_matching(f"{detail.question} {detail.answer}")
    tags = ["electrophoresis"]
    mapping = {
        "western_blot": {"western", "western blot", "蛋白印迹"},
        "northern_blot": {"northern", "northern blot", "northern 印迹"},
        "southern_blot": {"southern", "southern blot", "southern 印迹"},
        "agarose_gel": {"agarose", "琼脂糖"},
        "E-Gel": {"e-gel"},
        "SDS-PAGE": {"sds-page", "sds page"},
        "nucleic_acid_electrophoresis": {"dna", "rna", "核酸"},
    }
    for tag, terms in mapping.items():
        if any(term in text for term in terms):
            tags.append(tag)
    return dedupe_keep_order(tags)


def matched_terms(text: str, terms: Iterable[str]) -> list[str]:
    hits = [term for term in terms if term.lower() in text]
    return sorted(set(hits))


def normalize_for_matching(text: str) -> str:
    return clean_text(text).lower()


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(str(text or ""))).strip()


def dedupe_keep_order(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        clean = clean_text(value)
        if clean and clean not in seen:
            seen.add(clean)
            result.append(clean)
    return result


def write_jsonl(rows: Iterable[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_review_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "filter_label",
        "filter_score",
        "filter_reasons",
        "question",
        "answer_preview",
        "url",
        "source_page",
        "query",
        "result_page",
        "breadcrumbs",
        "fetch_error",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


if __name__ == "__main__":
    main()
