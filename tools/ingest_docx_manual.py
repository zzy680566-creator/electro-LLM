#!/usr/bin/env python3
"""
Convert a DOCX instrument manual into JSONL chunks for the local vector store.

The parser reads the DOCX package directly, so it does not require python-docx.
It preserves heading paths, tables, nearby image assets, and embedded objects in
metadata. The output schema matches tools/vector_store.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from lxml import etree


NS = {
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "o": "urn:schemas-microsoft-com:office:office",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
}

W_VAL = f"{{{NS['w']}}}val"
R_EMBED = f"{{{NS['r']}}}embed"
R_ID = f"{{{NS['r']}}}id"


@dataclass
class Block:
    kind: str
    text: str
    style: str = ""
    image_rids: list[str] = field(default_factory=list)
    object_rids: list[str] = field(default_factory=list)


@dataclass
class Section:
    heading: str
    level: int
    path: list[str]
    blocks: list[Block] = field(default_factory=list)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create RAG chunks from a DOCX instrument manual.")
    parser.add_argument("docx", help="Input DOCX file.")
    parser.add_argument("--out", required=True, help="Output chunks JSONL path.")
    parser.add_argument("--assets-dir", required=True, help="Directory for extracted media assets.")
    parser.add_argument("--doc-id", default="mfia_v100332", help="Stable document id.")
    parser.add_argument(
        "--title",
        default="微流成像颗粒分析系统用户使用说明书 V1.00.332",
        help="Manual title stored in each chunk.",
    )
    parser.add_argument("--instrument", default="微流成像颗粒分析系统", help="Instrument name.")
    parser.add_argument("--version", default="V1.00.332", help="Manual/software version.")
    parser.add_argument("--target-chars", type=int, default=1000, help="Preferred max chunk text length.")
    parser.add_argument("--min-chars", type=int, default=120, help="Merge tiny chunks below this length.")
    args = parser.parse_args()

    docx_path = Path(args.docx)
    out_path = Path(args.out)
    assets_dir = Path(args.assets_dir)

    rels = read_relationships(docx_path)
    blocks = read_document_blocks(docx_path)
    media_assets = extract_media(docx_path, rels, assets_dir)
    sections = build_sections(blocks)
    chunks = build_chunks(
        sections=sections,
        rels=rels,
        media_assets=media_assets,
        doc_id=args.doc_id,
        title=args.title,
        instrument=args.instrument,
        version=args.version,
        source_file=str(docx_path),
        target_chars=args.target_chars,
        min_chars=args.min_chars,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    summary = {
        "input": str(docx_path),
        "chunks": len(chunks),
        "blocks": len(blocks),
        "sections": len(sections),
        "assets": len(media_assets),
        "out": str(out_path),
        "assets_dir": str(assets_dir),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def read_relationships(docx_path: Path) -> dict[str, dict[str, str]]:
    with zipfile.ZipFile(docx_path) as docx:
        xml = docx.read("word/_rels/document.xml.rels")
    root = etree.fromstring(xml)
    rels = {}
    for rel in root:
        rel_id = rel.get("Id")
        if not rel_id:
            continue
        target = rel.get("Target", "")
        rels[rel_id] = {
            "type": rel.get("Type", "").rsplit("/", 1)[-1],
            "target": target,
            "target_mode": rel.get("TargetMode", ""),
            "part": target if target.startswith("word/") else f"word/{target}",
        }
    return rels


def read_document_blocks(docx_path: Path) -> list[Block]:
    with zipfile.ZipFile(docx_path) as docx:
        xml = docx.read("word/document.xml")
    root = etree.fromstring(xml)
    body = root.find("w:body", namespaces=NS)
    if body is None:
        return []

    blocks: list[Block] = []
    for child in body:
        tag = etree.QName(child).localname
        if tag == "p":
            block = parse_paragraph(child)
            if block.text or block.image_rids or block.object_rids:
                blocks.append(block)
        elif tag == "tbl":
            text = table_to_markdown(child)
            if text:
                blocks.append(Block(kind="table", text=text))
    return blocks


def parse_paragraph(node: etree._Element) -> Block:
    style_node = node.find("w:pPr/w:pStyle", namespaces=NS)
    style = style_node.get(W_VAL, "") if style_node is not None else ""
    text = "".join(node.xpath(".//w:t/text()", namespaces=NS)).strip()
    image_rids = [rid for rid in node.xpath(".//a:blip/@r:embed", namespaces=NS) if rid]
    object_rids = [rid for rid in node.xpath(".//o:OLEObject/@r:id", namespaces=NS) if rid]
    return Block(kind="paragraph", text=normalize_text(text), style=style, image_rids=image_rids, object_rids=object_rids)


def table_to_markdown(node: etree._Element) -> str:
    rows = []
    for row in node.findall(".//w:tr", namespaces=NS):
        cells = []
        for cell in row.findall("./w:tc", namespaces=NS):
            text = normalize_text(" ".join(cell.xpath(".//w:t/text()", namespaces=NS)))
            cells.append(text)
        if any(cells):
            rows.append(cells)
    if not rows:
        return ""

    width = max(len(row) for row in rows)
    padded = [row + [""] * (width - len(row)) for row in rows]
    lines = ["| " + " | ".join(padded[0]) + " |"]
    lines.append("| " + " | ".join(["---"] * width) + " |")
    for row in padded[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def extract_media(docx_path: Path, rels: dict[str, dict[str, str]], assets_dir: Path) -> dict[str, dict[str, str]]:
    assets_dir.mkdir(parents=True, exist_ok=True)
    media_assets = {}
    with zipfile.ZipFile(docx_path) as docx:
        for rid, rel in rels.items():
            if rel["type"] not in {"image", "oleObject"}:
                continue
            part = rel["part"]
            if part not in docx.namelist():
                continue
            suffix = Path(part).suffix.lower() or ".bin"
            asset_kind = "images" if rel["type"] == "image" else "objects"
            asset_dir = assets_dir / asset_kind
            asset_dir.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha1(part.encode("utf-8")).hexdigest()[:8]
            out_name = f"{rid}_{Path(part).stem}_{digest}{suffix}"
            out_path = asset_dir / out_name
            with docx.open(part) as source, out_path.open("wb") as target:
                shutil.copyfileobj(source, target)
            media_assets[rid] = {
                "asset_id": f"{asset_kind}:{rid}",
                "type": "image" if rel["type"] == "image" else "embedded_object",
                "path": str(out_path),
                "source_part": part,
                "content_type": rel["type"],
            }
    return media_assets


def build_sections(blocks: list[Block]) -> list[Section]:
    start = find_content_start(blocks)
    levels: dict[int, str] = {}
    sections: list[Section] = []
    current: Section | None = None

    for block in blocks[start:]:
        heading_level = get_heading_level(block)
        if heading_level:
            for level in list(levels):
                if level >= heading_level:
                    levels.pop(level, None)
            levels[heading_level] = strip_toc_page_number(block.text)
            path = [levels[level] for level in sorted(levels)]
            current = Section(heading=levels[heading_level], level=heading_level, path=path)
            sections.append(current)
            continue

        if current is None:
            current = Section(heading="文档说明", level=1, path=["文档说明"])
            sections.append(current)
        current.blocks.append(block)

    return [section for section in sections if section.blocks or section.heading]


def find_content_start(blocks: list[Block]) -> int:
    for index, block in enumerate(blocks):
        text = block.text.strip()
        if block.style == "3" and re.match(r"^1\.1\s*适用范围$", text):
            return index
    for index, block in enumerate(blocks):
        if block.style == "3" and re.match(r"^1\.\d+", block.text.strip()):
            return index
    return 0


def get_heading_level(block: Block) -> int | None:
    text = block.text.strip()
    if not text:
        return None
    if block.style in {"3", "Heading1", "1"} and re.match(r"^\d+\.\d+", text):
        return 2
    if block.style in {"4", "Heading2", "2"} and re.match(r"^\d+\.\d+\.\d+", text):
        return 3
    if block.style in {"5", "Heading3"} and re.match(r"^\d+(\.\d+){3,}", text):
        return 4
    if block.style in {"6", "Heading4"} and re.match(r"^\d+(\.\d+){4,}", text):
        return 5
    if re.match(r"^第[一二三四五六七八九十0-9]+章", text):
        return 1
    if re.match(r"^\d+\.\d+\s*", text) and len(text) < 80:
        return min(text.split(" ", 1)[0].count(".") + 1, 5)
    return None


def build_chunks(
    sections: list[Section],
    rels: dict[str, dict[str, str]],
    media_assets: dict[str, dict[str, str]],
    doc_id: str,
    title: str,
    instrument: str,
    version: str,
    source_file: str,
    target_chars: int,
    min_chars: int,
) -> list[dict]:
    chunks = []
    pending_texts: list[str] = []
    pending_assets: list[dict] = []
    chunk_index = 1

    for section in sections:
        parts: list[str] = []
        assets: list[dict] = []
        for block in section.blocks:
            block_assets = assets_for_block(block, media_assets)
            if block.kind == "table":
                content = f"表格：\n{block.text}"
            else:
                content = block.text
            if block_assets:
                assets.extend(block_assets)
                if not content:
                    content = "相关图片或嵌入对象。"
            if content:
                parts.append(content)

        if not parts and not assets:
            continue

        section_text = "\n".join(parts)
        section_assets = dedupe_assets(assets)
        for part_index, part in enumerate(split_section_text(section_text, target_chars), start=1):
            text = format_embedding_text(section.path, part)
            if len(part) < min_chars and chunks:
                previous = chunks[-1]
                same_section = previous["metadata"].get("section_path") == section.path
                if same_section and len(previous["text"]) + len(text) <= target_chars + 600:
                    previous["text"] = previous["text"] + "\n" + part
                    previous["metadata"]["assets"] = dedupe_assets(previous["metadata"].get("assets", []) + section_assets)
                    continue

            chunk = {
                "chunk_id": f"{doc_id}:manual:{chunk_index:06d}",
                "record_id": doc_id,
                "source": "instrument_manual",
                "title": title,
                "text": text,
                "metadata": {
                    "domain": "instrument_manual",
                    "instrument": instrument,
                    "manual_version": version,
                    "section": section.heading,
                    "section_path": section.path,
                    "chunk_type": infer_chunk_type(section.path, part, section_assets),
                    "part_index": part_index,
                    "assets": section_assets,
                    "source_file": source_file,
                },
            }
            chunks.append(chunk)
            chunk_index += 1

    return chunks


def assets_for_block(block: Block, media_assets: dict[str, dict[str, str]]) -> list[dict]:
    assets = []
    for rid in block.image_rids + block.object_rids:
        asset = media_assets.get(rid)
        if asset:
            assets.append(asset)
    return assets


def split_section_text(text: str, target_chars: int) -> Iterable[str]:
    text = text.strip()
    if len(text) <= target_chars:
        yield text
        return

    paragraphs = [item.strip() for item in re.split(r"\n+", text) if item.strip()]
    current: list[str] = []
    current_len = 0
    for paragraph in paragraphs:
        if current and current_len + len(paragraph) + 1 > target_chars:
            yield "\n".join(current)
            current = []
            current_len = 0
        if len(paragraph) > target_chars:
            for piece in split_long_paragraph(paragraph, target_chars):
                if current:
                    yield "\n".join(current)
                    current = []
                    current_len = 0
                yield piece
            continue
        current.append(paragraph)
        current_len += len(paragraph) + 1
    if current:
        yield "\n".join(current)


def split_long_paragraph(text: str, target_chars: int) -> Iterable[str]:
    sentences = re.split(r"(?<=[。；;])", text)
    current = ""
    for sentence in sentences:
        if current and len(current) + len(sentence) > target_chars:
            yield current.strip()
            current = ""
        current += sentence
    if current.strip():
        yield current.strip()


def format_embedding_text(section_path: list[str], text: str) -> str:
    return f"标题路径：{' > '.join(section_path)}\n内容：{text.strip()}"


def infer_chunk_type(section_path: list[str], text: str, assets: list[dict]) -> str:
    joined = " > ".join(section_path)
    if "维修" in joined or "故障" in joined or "未连接" in joined or "崩溃" in joined or "无响应" in joined:
        return "troubleshooting"
    if "安装" in joined or "步骤" in joined or re.search(r"(^|\n)\d+[、.]", text):
        return "procedure"
    if "规格" in joined or text.startswith("表格："):
        return "table" if text.startswith("表格：") else "specification"
    if assets:
        return "image_context"
    return "body"


def dedupe_assets(assets: list[dict]) -> list[dict]:
    seen = set()
    unique = []
    for asset in assets:
        key = asset.get("asset_id") or asset.get("path")
        if key in seen:
            continue
        seen.add(key)
        unique.append(asset)
    return unique


def strip_toc_page_number(text: str) -> str:
    return re.sub(r"(?<=\D)\d{1,3}$", "", text).strip()


def normalize_text(text: str) -> str:
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = text.replace(" :", "：")
    return text.strip()


if __name__ == "__main__":
    main()
