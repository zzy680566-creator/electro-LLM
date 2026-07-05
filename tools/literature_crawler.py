#!/usr/bin/env python3
"""
Collect electrophoresis literature metadata for a future RAG pipeline.

The crawler uses public APIs only:
- PubMed / NCBI E-utilities for biomedical literature.
- Crossref for DOI-oriented metadata.

It exports normalized JSONL records and RAG-ready chunks.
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
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


DEFAULT_QUERIES = [
    "electrophoresis SDS-PAGE troubleshooting",
    "agarose gel electrophoresis troubleshooting DNA",
    "capillary electrophoresis method optimization",
    "protein electrophoresis band smearing causes",
    "gel electrophoresis buffer voltage current overheating",
]

PUBMED_SEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PUBMED_FETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
CROSSREF_WORKS_URL = "https://api.crossref.org/works"


@dataclass(frozen=True)
class LiteratureRecord:
    record_id: str
    source: str
    title: str
    abstract: str
    authors: list[str]
    year: str
    journal: str
    doi: str
    pmid: str
    url: str
    query: str
    keywords: list[str]

    def to_dict(self) -> dict:
        return {
            "record_id": self.record_id,
            "source": self.source,
            "title": self.title,
            "abstract": self.abstract,
            "authors": self.authors,
            "year": self.year,
            "journal": self.journal,
            "doi": self.doi,
            "pmid": self.pmid,
            "url": self.url,
            "query": self.query,
            "keywords": self.keywords,
        }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Crawl electrophoresis literature metadata for RAG preparation."
    )
    parser.add_argument(
        "-q",
        "--query",
        action="append",
        help="Search query. Can be provided multiple times. Defaults to electrophoresis seed queries.",
    )
    parser.add_argument(
        "--source",
        choices=["pubmed", "crossref", "all"],
        default="all",
        help="Data source to crawl.",
    )
    parser.add_argument("--max-results", type=int, default=25, help="Max results per query per source.")
    parser.add_argument("--email", default="", help="Contact email for polite API usage.")
    parser.add_argument("--delay", type=float, default=0.35, help="Delay between API calls in seconds.")
    parser.add_argument("--out-dir", default="data/raw", help="Output directory.")
    parser.add_argument("--chunk-size", type=int, default=900, help="Approximate RAG chunk size in characters.")
    parser.add_argument("--chunk-overlap", type=int, default=120, help="Chunk overlap in characters.")
    args = parser.parse_args()

    queries = args.query or DEFAULT_QUERIES
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records: list[LiteratureRecord] = []
    for query in queries:
        if args.source in ("pubmed", "all"):
            records.extend(crawl_pubmed(query, args.max_results, args.email, args.delay))
        if args.source in ("crossref", "all"):
            records.extend(crawl_crossref(query, args.max_results, args.email, args.delay))

    records = dedupe_records(records)
    write_jsonl(out_dir / "literature_records.jsonl", (record.to_dict() for record in records))
    write_csv(out_dir / "literature_records.csv", records)
    write_jsonl(
        out_dir / "rag_chunks.jsonl",
        build_chunks(records, chunk_size=args.chunk_size, overlap=args.chunk_overlap),
    )

    print(f"Collected {len(records)} unique records")
    print(f"Wrote {out_dir / 'literature_records.jsonl'}")
    print(f"Wrote {out_dir / 'literature_records.csv'}")
    print(f"Wrote {out_dir / 'rag_chunks.jsonl'}")


def crawl_pubmed(query: str, max_results: int, email: str, delay: float) -> list[LiteratureRecord]:
    params = {
        "db": "pubmed",
        "term": query,
        "retmode": "json",
        "retmax": str(max_results),
        "sort": "relevance",
    }
    if email:
        params["email"] = email

    data = fetch_json(PUBMED_SEARCH_URL, params)
    ids = data.get("esearchresult", {}).get("idlist", [])
    if not ids:
        return []

    time.sleep(delay)
    xml_text = fetch_text(
        PUBMED_FETCH_URL,
        {
            "db": "pubmed",
            "id": ",".join(ids),
            "retmode": "xml",
            **({"email": email} if email else {}),
        },
    )
    return parse_pubmed_xml(xml_text, query)


def crawl_crossref(query: str, max_results: int, email: str, delay: float) -> list[LiteratureRecord]:
    params = {
        "query": query,
        "rows": str(max_results),
        "select": "DOI,title,author,published-print,published-online,container-title,abstract,URL,type",
        "filter": "type:journal-article",
        "sort": "score",
        "order": "desc",
    }
    if email:
        params["mailto"] = email

    data = fetch_json(CROSSREF_WORKS_URL, params)
    items = data.get("message", {}).get("items", [])
    time.sleep(delay)

    records = []
    for item in items:
        doi = clean_text(item.get("DOI", ""))
        title = clean_text(first(item.get("title", [])))
        abstract = clean_abstract(item.get("abstract", ""))
        journal = clean_text(first(item.get("container-title", [])))
        year = extract_crossref_year(item)
        authors = parse_crossref_authors(item.get("author", []))
        url = clean_text(item.get("URL", "")) or (f"https://doi.org/{doi}" if doi else "")
        if not title:
            continue
        records.append(
            LiteratureRecord(
                record_id=f"crossref:{doi or slugify(title)}",
                source="crossref",
                title=title,
                abstract=abstract,
                authors=authors,
                year=year,
                journal=journal,
                doi=doi,
                pmid="",
                url=url,
                query=query,
                keywords=extract_keywords(query, title, abstract),
            )
        )
    return records


def parse_pubmed_xml(xml_text: str, query: str) -> list[LiteratureRecord]:
    root = ET.fromstring(xml_text)
    records = []
    for article in root.findall(".//PubmedArticle"):
        medline = article.find("MedlineCitation")
        if medline is None:
            continue
        pmid = text_of(medline.find("PMID"))
        article_node = medline.find("Article")
        if article_node is None:
            continue

        title = clean_text("".join(article_node.findtext("ArticleTitle", default="")))
        abstract = parse_pubmed_abstract(article_node)
        journal = clean_text(article_node.findtext("Journal/Title", default=""))
        year = (
            article_node.findtext("Journal/JournalIssue/PubDate/Year", default="")
            or article_node.findtext("Journal/JournalIssue/PubDate/MedlineDate", default="")[:4]
        )
        doi = ""
        for article_id in article.findall(".//ArticleId"):
            if article_id.attrib.get("IdType") == "doi":
                doi = clean_text(article_id.text or "")
                break

        authors = []
        for author in article_node.findall(".//Author"):
            last = author.findtext("LastName", default="")
            fore = author.findtext("ForeName", default="")
            collective = author.findtext("CollectiveName", default="")
            name = clean_text(f"{fore} {last}".strip() or collective)
            if name:
                authors.append(name)

        if not title:
            continue
        records.append(
            LiteratureRecord(
                record_id=f"pubmed:{pmid}",
                source="pubmed",
                title=title,
                abstract=abstract,
                authors=authors,
                year=clean_text(year),
                journal=journal,
                doi=doi,
                pmid=pmid,
                url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else "",
                query=query,
                keywords=extract_keywords(query, title, abstract),
            )
        )
    return records


def parse_pubmed_abstract(article_node: ET.Element) -> str:
    parts = []
    for abstract_text in article_node.findall(".//AbstractText"):
        label = abstract_text.attrib.get("Label", "")
        text = "".join(abstract_text.itertext())
        if label:
            parts.append(f"{label}: {text}")
        else:
            parts.append(text)
    return clean_text(" ".join(parts))


def fetch_json(url: str, params: dict[str, str]) -> dict:
    return json.loads(fetch_text(url, params))


def fetch_text(url: str, params: dict[str, str]) -> str:
    full_url = f"{url}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(
        full_url,
        headers={
            "User-Agent": "electrophoresis-rag-crawler/0.1",
            "Accept": "application/json, application/xml, text/xml, */*",
        },
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read().decode("utf-8", errors="replace")


def dedupe_records(records: Iterable[LiteratureRecord]) -> list[LiteratureRecord]:
    seen = set()
    unique = []
    for record in records:
        key = normalize_doi(record.doi) if record.doi else normalize_key(record.title)
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(record)
    return unique


def build_chunks(records: Iterable[LiteratureRecord], chunk_size: int, overlap: int) -> Iterable[dict]:
    for record in records:
        text = "\n".join(
            part
            for part in [
                f"Title: {record.title}",
                f"Journal: {record.journal}" if record.journal else "",
                f"Year: {record.year}" if record.year else "",
                f"DOI: {record.doi}" if record.doi else "",
                f"PMID: {record.pmid}" if record.pmid else "",
                f"Abstract: {record.abstract}" if record.abstract else "",
            ]
            if part
        )
        for index, chunk in enumerate(split_text(text, chunk_size, overlap), start=1):
            yield {
                "chunk_id": f"{record.record_id}:chunk:{index}",
                "record_id": record.record_id,
                "source": record.source,
                "title": record.title,
                "text": chunk,
                "metadata": {
                    "journal": record.journal,
                    "year": record.year,
                    "doi": record.doi,
                    "pmid": record.pmid,
                    "url": record.url,
                    "query": record.query,
                    "keywords": record.keywords,
                },
            }


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    text = clean_text(text)
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary = max(text.rfind(". ", start, end), text.rfind("; ", start, end), text.rfind("。", start, end))
            if boundary > start + chunk_size // 2:
                end = boundary + 1
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(0, end - overlap)
    return chunks


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, records: Iterable[LiteratureRecord]) -> None:
    fields = ["record_id", "source", "title", "year", "journal", "doi", "pmid", "url", "query", "keywords"]
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for record in records:
            data = record.to_dict()
            data["keywords"] = "; ".join(record.keywords)
            writer.writerow({field: data[field] for field in fields})


def clean_abstract(value: str) -> str:
    value = re.sub(r"</?jats:[^>]+>", " ", value or "")
    value = re.sub(r"<[^>]+>", " ", value)
    return clean_text(value)


def clean_text(value: str) -> str:
    value = html.unescape(value or "")
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def extract_crossref_year(item: dict) -> str:
    for key in ("published-print", "published-online"):
        date_parts = item.get(key, {}).get("date-parts", [])
        if date_parts and date_parts[0]:
            return str(date_parts[0][0])
    return ""


def parse_crossref_authors(authors: list[dict]) -> list[str]:
    names = []
    for author in authors:
        given = author.get("given", "")
        family = author.get("family", "")
        name = clean_text(f"{given} {family}".strip())
        if name:
            names.append(name)
    return names


def extract_keywords(query: str, title: str, abstract: str) -> list[str]:
    seed = f"{query} {title} {abstract}".lower()
    vocabulary = [
        "electrophoresis",
        "sds-page",
        "agarose",
        "capillary electrophoresis",
        "protein",
        "dna",
        "rna",
        "gel",
        "buffer",
        "voltage",
        "current",
        "smearing",
        "troubleshooting",
        "overheating",
        "migration",
    ]
    return [word for word in vocabulary if word in seed]


def normalize_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def normalize_doi(value: object) -> str:
    text = clean_text(str(value or ""))
    text = re.sub(r"^https?://(dx\.)?doi\.org/", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^doi:\s*", "", text, flags=re.IGNORECASE)
    text = text.strip().strip(".")
    match = re.search(r"10\.\d{4,9}/\S+", text, flags=re.IGNORECASE)
    return match.group(0).rstrip(".,;)]}").lower() if match else ""


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug[:80] or "untitled"


def first(values: list[str]) -> str:
    return values[0] if values else ""


def text_of(node: ET.Element | None) -> str:
    return clean_text(node.text if node is not None else "")


if __name__ == "__main__":
    main()
