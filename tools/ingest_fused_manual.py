#!/usr/bin/env python3
"""
Create fused manual chunks: Docling text structure + DOCX XML image binding.

Docling provides cleaner headings/lists/tables. The DOCX XML parser provides
more reliable image anchors via relationship ids near the original paragraphs.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from docling.document_converter import DocumentConverter

from ingest_docling_manual import parse_markdown_sections
from ingest_docx_manual import (
    assets_for_block,
    build_sections,
    dedupe_assets,
    extract_media,
    format_embedding_text,
    infer_chunk_type,
    read_document_blocks,
    read_relationships,
    split_section_text,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create fused Docling+XML RAG chunks from a DOCX manual.")
    parser.add_argument("docx", help="Input DOCX file. Prefer an ASCII path on Windows.")
    parser.add_argument("--out", required=True, help="Output chunks JSONL path.")
    parser.add_argument("--assets-dir", required=True, help="Directory for extracted media assets.")
    parser.add_argument("--docling-md", help="Optional path to save Docling Markdown.")
    parser.add_argument("--docling-json", help="Optional path to save Docling JSON.")
    parser.add_argument("--doc-id", default="mfia_v100332_fused", help="Stable document id.")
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
        path = Path(args.docling_md)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(markdown, encoding="utf-8")
    if args.docling_json:
        path = Path(args.docling_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(document.export_to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    rels = read_relationships(docx_path)
    media_assets = extract_media(docx_path, rels, Path(args.assets_dir))
    xml_sections = build_sections(read_document_blocks(docx_path))
    xml_assets_by_key = build_xml_asset_map(xml_sections, media_assets)
    docling_sections = parse_markdown_sections(markdown)

    chunks = build_fused_chunks(
        docling_sections=docling_sections,
        xml_assets_by_key=xml_assets_by_key,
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

    assets_bound = sum(1 for chunk in chunks if chunk["metadata"].get("assets"))
    print(
        json.dumps(
            {
                "input": str(docx_path),
                "parser": "docling+xml_fused",
                "chunks": len(chunks),
                "docling_sections": len(docling_sections),
                "xml_sections": len(xml_sections),
                "assets": len(media_assets),
                "chunks_with_assets": assets_bound,
                "out": str(out_path),
                "assets_dir": str(Path(args.assets_dir)),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def build_xml_asset_map(xml_sections: list, media_assets: dict[str, dict[str, str]]) -> dict[str, list[dict]]:
    by_key: dict[str, list[dict]] = {}
    for section in xml_sections:
        assets = []
        for block in section.blocks:
            assets.extend(assets_for_block(block, media_assets))
        assets = [with_binding(asset, section.path) for asset in dedupe_assets(assets)]
        if not assets:
            continue
        key = heading_key(section.heading)
        if key:
            by_key.setdefault(key, [])
            by_key[key] = dedupe_assets(by_key[key] + assets)
    return by_key


def build_fused_chunks(
    docling_sections: list[dict],
    xml_assets_by_key: dict[str, list[dict]],
    doc_id: str,
    title: str,
    instrument: str,
    version: str,
    source_file: str,
    target_chars: int,
) -> list[dict]:
    chunks = []
    chunk_index = 1

    for section in docling_sections:
        text = "\n".join(section["lines"]).strip()
        if not text:
            continue

        section_assets = lookup_assets(section, xml_assets_by_key)
        asset_cursor = 0
        parts = list(split_section_text(text, target_chars))
        for part_index, part in enumerate(parts, start=1):
            part_assets, asset_cursor = assets_for_part(part, section_assets, asset_cursor, len(parts))
            embedding_text = format_embedding_text(section["path"], part)
            chunk = {
                "chunk_id": f"{doc_id}:manual:{chunk_index:06d}",
                "record_id": doc_id,
                "source": "instrument_manual_fused",
                "title": title,
                "text": embedding_text,
                "metadata": {
                    "domain": "instrument_manual",
                    "parser": "docling+xml_fused",
                    "instrument": instrument,
                    "manual_version": version,
                    "section": section["heading"],
                    "section_path": section["path"],
                    "chunk_type": infer_chunk_type(section["path"], part, part_assets),
                    "part_index": part_index,
                    "assets": part_assets,
                    "source_file": source_file,
                },
            }
            chunks.append(chunk)
            chunk_index += 1

    return chunks


def lookup_assets(section: dict, xml_assets_by_key: dict[str, list[dict]]) -> list[dict]:
    return xml_assets_by_key.get(heading_key(section["heading"]), [])


def assets_for_part(part: str, section_assets: list[dict], asset_cursor: int, part_count: int) -> tuple[list[dict], int]:
    if not section_assets:
        return [], asset_cursor

    figure_count = len(re.findall(r"(?m)^\u56fe\d", part))
    if figure_count:
        selected = section_assets[asset_cursor : asset_cursor + figure_count]
        return dedupe_assets(selected), asset_cursor + figure_count

    if part_count == 1:
        return dedupe_assets(section_assets), len(section_assets)

    return [], asset_cursor


def with_binding(asset: dict, section_path: list[str]) -> dict:
    enriched = dict(asset)
    enriched["bound_by"] = "docx_xml_section"
    enriched["xml_section_path"] = section_path
    return enriched


def heading_key(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    chapter = re.match(r"^第([一二三四五六七八九十0-9]+)章", cleaned)
    if chapter:
        return f"chapter:{chapter.group(1)}"
    number = re.match(r"^(\d+(?:\.\d+)*)", cleaned)
    if number:
        return f"number:{number.group(1)}"
    return cleaned.lower()


if __name__ == "__main__":
    main()
