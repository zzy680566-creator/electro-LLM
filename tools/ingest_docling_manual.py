#!/usr/bin/env python3
"""
Convert a DOCX instrument manual with Docling, then emit vector-store JSONL.

Docling is used for the document text/heading/table conversion. The DOCX package
is still inspected directly to extract media assets, because instrument manuals
often need screenshots kept as retrievable source assets.
"""

from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path

from docling.document_converter import DocumentConverter

from ingest_docx_manual import (
    dedupe_assets,
    extract_media,
    format_embedding_text,
    infer_chunk_type,
    read_relationships,
    split_section_text,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create RAG chunks from a DOCX manual using Docling.")
    parser.add_argument("docx", help="Input DOCX file. Prefer an ASCII path on Windows.")
    parser.add_argument("--out", required=True, help="Output chunks JSONL path.")
    parser.add_argument("--assets-dir", required=True, help="Directory for extracted media assets.")
    parser.add_argument("--docling-md", help="Optional path to save Docling Markdown.")
    parser.add_argument("--docling-json", help="Optional path to save Docling JSON.")
    parser.add_argument("--doc-id", default="mfia_v100332_docling", help="Stable document id.")
    parser.add_argument(
        "--title",
        default="微流成像颗粒分析系统用户使用说明书 V1.00.332",
        help="Manual title stored in each chunk.",
    )
    parser.add_argument("--instrument", default="微流成像颗粒分析系统", help="Instrument name.")
    parser.add_argument("--version", default="V1.00.332", help="Manual/software version.")
    parser.add_argument("--target-chars", type=int, default=1000, help="Preferred max chunk text length.")
    args = parser.parse_args()

    docx_path = Path(args.docx)
    converter = DocumentConverter()
    result = converter.convert(docx_path)
    document = result.document
    markdown = document.export_to_markdown()

    if args.docling_md:
        md_path = Path(args.docling_md)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(markdown, encoding="utf-8")
    if args.docling_json:
        json_path = Path(args.docling_json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(document.export_to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    rels = read_relationships(docx_path)
    media_assets = extract_media(docx_path, rels, Path(args.assets_dir))
    ordered_assets = order_assets(media_assets)
    sections = parse_markdown_sections(markdown)
    chunks = build_chunks_from_sections(
        sections=sections,
        ordered_assets=ordered_assets,
        doc_id=args.doc_id,
        title=args.title,
        instrument=args.instrument,
        version=args.version,
        source_file=str(docx_path),
        target_chars=args.target_chars,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    print(
        json.dumps(
            {
                "input": str(docx_path),
                "parser": "docling",
                "chunks": len(chunks),
                "sections": len(sections),
                "assets": len(media_assets),
                "out": str(out_path),
                "assets_dir": str(Path(args.assets_dir)),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def parse_markdown_sections(markdown: str) -> list[dict]:
    lines = [html.unescape(line.rstrip()) for line in markdown.splitlines()]
    start_index = find_content_start(lines)
    sections: list[dict] = []
    stack: dict[int, str] = {}
    current: dict | None = None

    for raw_line in lines[start_index:]:
        line = raw_line.strip()
        if not line:
            continue
        heading = re.match(r"^(#{2,8})\s+(.+?)\s*$", line)
        if heading:
            level = len(heading.group(1)) - 1
            title = clean_heading(heading.group(2))
            if not title:
                continue
            for existing in list(stack):
                if existing >= level:
                    stack.pop(existing, None)
            stack[level] = title
            current = {"heading": title, "level": level, "path": [stack[i] for i in sorted(stack)], "lines": []}
            sections.append(current)
            continue

        if current is None:
            continue
        cleaned = clean_line(line)
        if cleaned:
            current["lines"].append(cleaned)

    return [section for section in sections if section["lines"]]


def find_content_start(lines: list[str]) -> int:
    for index, line in enumerate(lines):
        if re.match(r"^##\s+第1章", line.strip()):
            return index
    for index, line in enumerate(lines):
        if re.match(r"^###\s+1\.1\s*适用范围", line.strip()):
            return index
    return 0


def clean_heading(text: str) -> str:
    text = re.sub(r"[*_`]+", "", text)
    text = re.sub(r"\s+\d{1,3}$", "", text)
    return text.strip()


def clean_line(text: str) -> str:
    if re.fullmatch(r"<!--\s*image\s*-->", text.strip(), flags=re.IGNORECASE):
        return ""
    text = re.sub(r"[*_`]+", "", text)
    text = re.sub(r"<!--.*?-->", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def build_chunks_from_sections(
    sections: list[dict],
    ordered_assets: list[dict],
    doc_id: str,
    title: str,
    instrument: str,
    version: str,
    source_file: str,
    target_chars: int,
) -> list[dict]:
    chunks = []
    asset_index = 0
    chunk_index = 1

    for section in sections:
        text = "\n".join(section["lines"]).strip()
        if not text:
            continue

        figure_count = sum(1 for line in section["lines"] if re.match(r"^\u56fe\d", line))
        section_assets = ordered_assets[asset_index : asset_index + figure_count]
        asset_index += figure_count

        for part_index, part in enumerate(split_section_text(text, target_chars), start=1):
            embedding_text = format_embedding_text(section["path"], part)
            chunk = {
                "chunk_id": f"{doc_id}:manual:{chunk_index:06d}",
                "record_id": doc_id,
                "source": "instrument_manual_docling",
                "title": title,
                "text": embedding_text,
                "metadata": {
                    "domain": "instrument_manual",
                    "parser": "docling",
                    "instrument": instrument,
                    "manual_version": version,
                    "section": section["heading"],
                    "section_path": section["path"],
                    "chunk_type": infer_chunk_type(section["path"], part, section_assets),
                    "part_index": part_index,
                    "assets": dedupe_assets(section_assets),
                    "source_file": source_file,
                },
            }
            chunks.append(chunk)
            chunk_index += 1

    return chunks


def order_assets(media_assets: dict[str, dict[str, str]]) -> list[dict]:
    def key(item: tuple[str, dict[str, str]]) -> tuple[int, str]:
        rid = item[0]
        match = re.search(r"\d+", rid)
        return (int(match.group(0)) if match else 10**9, rid)

    return [asset for _, asset in sorted(media_assets.items(), key=key) if asset.get("type") == "image"]


if __name__ == "__main__":
    main()
