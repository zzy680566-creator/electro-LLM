#!/usr/bin/env python3
"""Clean selected Markdown documents before RAG chunking.

This tool is intentionally opt-in. It does not scan the full corpus and it does
not overwrite source Markdown unless the caller explicitly asks for the same
path with --force.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


PROFILES = {
    "auto",
    "research_article",
    "protocol",
    "technical_handbook",
    "vendor_faq_guide",
    "cheat_sheet",
}

EXPERIMENT_SIGNALS = [
    "sds-page",
    "sds page",
    "electrophoresis",
    "polyacrylamide",
    "sample buffer",
    "running buffer",
    "gel percentage",
    "voltage",
    "current",
    "temperature",
    "bis-tris",
    "tris-glycine",
    "tris-acetate",
    "coomassie",
    "silver stain",
    "nativepage",
    "nupage",
    "reducing",
    "non-reducing",
    "disulfide",
    "smiling",
    "streaking",
    "resolution",
    "band",
    "cause",
    "solution",
    "troubleshoot",
    "prepare",
    "load",
    "run",
    "stain",
    "destain",
]

COMMERCIAL_PATTERNS = {
    "get_quote": re.compile(r"^\s*Get Quote\s*$", re.IGNORECASE),
    "compound_of_interest": re.compile(r"^\s*Compound of Interest\s*$", re.IGNORECASE),
    "compound_name": re.compile(r"^\s*Compound Name:\s*.+$", re.IGNORECASE),
    "catalog_number": re.compile(r"^\s*(Cat\.?|Catalog)\s*No\.?:\s*.+$", re.IGNORECASE),
    "cas_number": re.compile(r"^\s*CAS\s*No\.?:\s*[\w-]+.*$", re.IGNORECASE),
    "vendor_author": re.compile(r"^\s*Author:\s*(BenchChem|Smolecule)\b.*$", re.IGNORECASE),
    "vendor_date": re.compile(r"^\s*Date:\s*(January|February|March|April|May|June|July|August|September|October|November|December)\b.*$", re.IGNORECASE),
}

PROTOCOL_PATTERNS = {
    "protocols_io_account": re.compile(
        r"(Create\s*&\s*collaborate|Create free account|Edit and publish protocols)",
        re.IGNORECASE,
    ),
    "license_block": re.compile(
        r"^\s*License:\s*This is an open access protocol distributed under the terms of the Creative Commons",
        re.IGNORECASE,
    ),
    "protocol_citation": re.compile(r"^\s*Protocol Citation:\s*.+$", re.IGNORECASE),
}

HANDBOOK_PATTERNS = {
    "product_portfolio": re.compile(r"\b(product portfolio|complete listing of all available products)\b", re.IGNORECASE),
    "contact_sales": re.compile(r"\b(contact us|request a quote|ordering information)\b", re.IGNORECASE),
}

HANDBOOK_LINE_PATTERNS = {
    "vendor_learn_more_link": re.compile(r"^\s*Learn more at\s+\S+", re.IGNORECASE),
    "research_use_only": re.compile(r"\bFor Research Use Only\b", re.IGNORECASE),
    "copyright_trademark_block": re.compile(
        r"\b(?:all trademarks are the property|all rights reserved|Thermo Fisher Scientific Inc\.)\b",
        re.IGNORECASE,
    ),
}

CATALOG_HEADER_LINES = {"product", "quantity", "cat. no.", "cat no.", "catalog no.", "catalog no"}


@dataclass
class CleanResult:
    cleaned_markdown: str
    report: dict


def clean_markdown(markdown: str, profile: str = "auto", source_path: str = "") -> CleanResult:
    resolved_profile = detect_profile(markdown, source_path) if profile == "auto" else validate_profile(profile)
    blocks = split_blocks(markdown)
    repeated_lines = repeated_noise_lines(blocks)

    cleaned_blocks: list[str] = []
    removed_blocks = 0
    modified_blocks = 0
    kept_blocks = 0
    rules_hit: Counter[str] = Counter()

    for block in blocks:
        decision, cleaned, hit_names = clean_block(block, resolved_profile, repeated_lines)
        rules_hit.update(hit_names)
        if decision == "remove":
            removed_blocks += 1
            continue
        if cleaned != block:
            modified_blocks += 1
        else:
            kept_blocks += 1
        if cleaned.strip():
            cleaned_blocks.append(cleaned.strip())

    cleaned_markdown = normalize_markdown("\n\n".join(cleaned_blocks))
    report = {
        "profile": resolved_profile,
        "source_path": source_path,
        "input_blocks": len(blocks),
        "kept_blocks": kept_blocks,
        "modified_blocks": modified_blocks,
        "removed_blocks": removed_blocks,
        "rules_hit": dict(sorted(rules_hit.items())),
    }
    return CleanResult(cleaned_markdown=cleaned_markdown, report=report)


def validate_profile(profile: str) -> str:
    if profile not in PROFILES - {"auto"}:
        raise ValueError(f"Unsupported profile: {profile}")
    return profile


def detect_profile(markdown: str, source_path: str = "") -> str:
    sample = f"{source_path}\n{markdown[:4000]}".lower()
    if any(token in sample for token in ["technical support center", "get quote", "compound of interest"]):
        return "vendor_faq_guide"
    if any(token in sample for token in ["protocols.io", "protocol citation", "create free account"]):
        return "protocol"
    if any(token in sample for token in ["technical handbook", "technical manual", "ge healthcare", "thermo fisher", "cytiva"]):
        return "technical_handbook"
    if any(token in sample for token in ["cheat sheet", "mnemonic"]):
        return "cheat_sheet"
    return "research_article"


def split_blocks(markdown: str) -> list[str]:
    text = markdown.replace("\r\n", "\n").replace("\r", "\n")
    raw_blocks = re.split(r"\n\s*\n", text)
    return [block.strip() for block in raw_blocks if block.strip()]


def repeated_noise_lines(blocks: list[str]) -> set[str]:
    counts: Counter[str] = Counter()
    for block in blocks:
        for line in block.splitlines():
            normalized = normalize_line(line)
            if 8 <= len(normalized) <= 140:
                counts[normalized] += 1
    return {line for line, count in counts.items() if count >= 3 and not has_experiment_value(line)}


def clean_block(block: str, profile: str, repeated_lines: set[str]) -> tuple[str, str, list[str]]:
    if is_heading(block):
        heading_hits = removable_heading_hits(block, profile)
        if heading_hits:
            return "remove", "", heading_hits
        return "keep", clean_heading(block), []

    block_hits = removable_block_hits(block, profile)
    if block_hits:
        return "remove", "", block_hits

    lines = block.splitlines()
    cleaned_lines: list[str] = []
    hits: list[str] = []

    for line in lines:
        normalized = normalize_line(line)
        if normalized in repeated_lines:
            hits.append("repeated_header_footer")
            continue

        remove_line, line_hits = should_remove_line(line, profile)
        hits.extend(line_hits)
        if remove_line:
            continue
        cleaned_lines.append(clean_text_line(line, profile))

    cleaned = "\n".join(line for line in cleaned_lines if line.strip()).strip()
    if not cleaned:
        return "remove", "", hits or ["empty_after_cleaning"]

    block_hits = removable_block_hits(cleaned, profile)
    if block_hits:
        return "remove", "", hits + block_hits
    if should_remove_block(cleaned, profile):
        return "remove", "", hits or ["low_value_noise_block"]

    return "keep", cleaned, hits


def should_remove_line(line: str, profile: str) -> tuple[bool, list[str]]:
    hits: list[str] = []
    if profile in {"technical_handbook", "vendor_faq_guide"}:
        if looks_like_page_number_line(line):
            return True, ["page_number"]
        if normalize_line(line).lower() in CATALOG_HEADER_LINES:
            return True, ["repeated_catalog_header"]
        if normalize_table_noise_text(line).lower() in {"product quantity cat. no.", "product quantity cat no"}:
            return True, ["repeated_catalog_header"]
        if re.search(r"\bDownload\b.+\bLearn more at\s+thermofisher\.com/\S+", line, re.IGNORECASE):
            return True, ["vendor_learn_more_link"]
        if re.search(r"\bLearn more at\s+thermofisher\.com/\S+", line, re.IGNORECASE) and not has_experiment_value(line):
            return True, ["vendor_learn_more_link"]
        for name, pattern in HANDBOOK_LINE_PATTERNS.items():
            if pattern.search(line):
                return True, [name]

    if profile == "vendor_faq_guide":
        for name, pattern in COMMERCIAL_PATTERNS.items():
            if pattern.search(line):
                hits.append(name)
                return True, hits

    if profile in {"protocol", "vendor_faq_guide"}:
        for name, pattern in PROTOCOL_PATTERNS.items():
            if pattern.search(line):
                hits.append(name)
                return True, hits

    if profile in {"technical_handbook", "vendor_faq_guide"}:
        for name, pattern in HANDBOOK_PATTERNS.items():
            if pattern.search(line) and not has_experiment_value(line):
                hits.append(name)
                return True, hits

    if profile == "cheat_sheet" and re.search(r"\b(created by|top scorers|future top scorers)\b", line, re.IGNORECASE):
        return True, ["cheat_sheet_promo"]

    return False, hits


def should_remove_block(block: str, profile: str) -> bool:
    if removable_block_hits(block, profile):
        return True

    if has_experiment_value(block):
        return False

    low = block.lower()
    if profile == "vendor_faq_guide":
        if any(token in low for token in ["get quote", "compound of interest", "cat. no.", "cas no."]):
            return True
        if "welcome to" in low and "technical support center" in low:
            return True

    if profile == "protocol":
        if any(token in low for token in ["create free account", "edit and publish protocols", "creative commons attribution license"]):
            return True

    return False


def removable_block_hits(block: str, profile: str) -> list[str]:
    if profile not in {"technical_handbook", "vendor_faq_guide"}:
        return []
    if looks_like_troubleshooting_table(block):
        return []
    checks = [
        ("table_of_contents", looks_like_toc_block),
        ("empty_notes_page", looks_like_empty_notes_block),
        ("copyright_trademark_block", looks_like_copyright_block),
        ("ordering_table", looks_like_ordering_table),
    ]
    return [name for name, check in checks if check(block)]


def removable_heading_hits(block: str, profile: str) -> list[str]:
    if profile not in {"technical_handbook", "vendor_faq_guide"}:
        return []
    heading = normalize_heading_text(block)
    if HANDBOOK_LINE_PATTERNS["vendor_learn_more_link"].search(heading):
        return ["vendor_learn_more_link"]
    if heading.lower() == "ordering information":
        return ["ordering_table"]
    return []


def has_experiment_value(text: str) -> bool:
    low = text.lower()
    if any(signal in low for signal in EXPERIMENT_SIGNALS):
        return True
    if re.search(r"\b\d+(?:\.\d+)?\s*(?:v|ma|a|h|min|s|%|mm|mM|M|x|c|°c|kDa|µL|uL)\b", text, re.IGNORECASE):
        return True
    return False


def looks_like_page_number_line(line: str) -> bool:
    return bool(re.fullmatch(r"\s*\d{1,3}\s*", line))


def looks_like_troubleshooting_table(block: str) -> bool:
    low = block.lower()
    return all(token in low for token in ["observation", "possible cause", "suggested solution"])


def looks_like_toc_block(block: str) -> bool:
    lines = [normalize_line(line) for line in block.splitlines() if line.strip()]
    if not lines:
        return False
    low = "\n".join(lines).lower()
    if lines[0].lower() != "contents" and "table of contents" not in low:
        return False
    known_items = [
        "electrophoresis overview",
        "choosing the right protein gel",
        "gel selection guide",
        "ordering information",
        "troubleshooting tips",
    ]
    item_hits = sum(1 for item in known_items if item in low)
    page_number_lines = sum(1 for line in lines if looks_like_page_number_line(line))
    return item_hits >= 2 or page_number_lines >= 3


def looks_like_empty_notes_block(block: str) -> bool:
    lines = [normalize_line(line).lower() for line in block.splitlines() if line.strip()]
    return bool(lines) and "notes" in lines and all(line == "notes" or looks_like_page_number_line(line) for line in lines)


def looks_like_copyright_block(block: str) -> bool:
    low = block.lower()
    return (
        "for research use only" in low
        or "all trademarks are the property" in low
        or ("all rights reserved" in low and "thermo fisher" in low)
    )


def looks_like_ordering_table(block: str) -> bool:
    if looks_like_troubleshooting_table(block):
        return False
    low = block.lower()
    lines = [normalize_line(line) for line in block.splitlines() if line.strip()]
    searchable = normalize_table_noise_text(block)
    searchable_low = searchable.lower()
    header_hits = sum(1 for line in lines if line.lower() in CATALOG_HEADER_LINES)
    catalog_codes = re.findall(r"\b[A-Z]{1,5}\d{3,}[A-Z0-9]*\b", block)
    has_ordering_heading = "ordering information" in low
    has_catalog_header = (
        "product" in searchable_low
        and "quantity" in searchable_low
        and ("cat. no." in searchable_low or "cat no." in searchable_low or "catalog no" in searchable_low)
    )
    if has_ordering_heading and (has_catalog_header or len(catalog_codes) >= 2):
        return True
    if has_catalog_header and len(catalog_codes) >= 2:
        return True
    if header_hits >= 2 and len(catalog_codes) >= 4 and not has_experiment_value(block):
        return True
    if has_catalog_header and looks_like_markdown_catalog_table(block):
        return True
    if looks_like_markdown_catalog_row(block):
        return True
    return False


def normalize_heading_text(block: str) -> str:
    return re.sub(r"\s+", " ", block.strip().lstrip("#").strip())


def normalize_table_noise_text(block: str) -> str:
    text = str(block or "")
    text = re.sub(r"<br\s*/?>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[*_`|]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def looks_like_markdown_catalog_table(block: str) -> bool:
    lines = [line.strip() for line in str(block or "").splitlines() if line.strip()]
    pipe_lines = [line for line in lines if line.count("|") >= 2]
    if not pipe_lines:
        return False
    catalog_codes = re.findall(r"\b[A-Z]{1,5}\d{3,}[A-Z0-9]*\b", block)
    return len(catalog_codes) >= 1


def looks_like_markdown_catalog_row(block: str) -> bool:
    if "|" not in block:
        return False
    if not re.search(r"\b[A-Z]{1,5}\d{3,}[A-Z0-9]*\b", block):
        return False
    return bool(re.search(r"\b\d+\s+(?:gels?|kits?|cassettes?|combs?|packs?|boxes?)\b", block, re.IGNORECASE))


def is_heading(block: str) -> bool:
    return bool(re.fullmatch(r"#{1,6}\s+.+", block.strip()))


def clean_heading(block: str) -> str:
    return re.sub(r"\s+", " ", block).strip()


def clean_text_line(line: str, profile: str) -> str:
    line = re.sub(r"\bSDS PAGE\b", "SDS-PAGE", line, flags=re.IGNORECASE)
    line = re.sub(r"\bnon reducing\b", "non-reducing", line, flags=re.IGNORECASE)
    line = re.sub(r"\breducing/non reducing\b", "reducing/non-reducing", line, flags=re.IGNORECASE)
    if profile == "vendor_faq_guide":
        line = re.sub(r"^\s*A Guide for Researchers, Scientists, and Drug Development Professionals\s*$", "", line)
    return re.sub(r"[ \t]+", " ", line).strip()


def normalize_line(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip()


def normalize_markdown(markdown: str) -> str:
    markdown = re.sub(r"\n{3,}", "\n\n", markdown.strip())
    return markdown + ("\n" if markdown else "")


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean selected Markdown before RAG chunking.")
    parser.add_argument("--input", required=True, help="Input Markdown path.")
    parser.add_argument("--output", required=True, help="Output cleaned Markdown path.")
    parser.add_argument("--profile", choices=sorted(PROFILES), default="auto", help="Cleaning profile.")
    parser.add_argument("--report", help="Optional JSON cleaning report path.")
    parser.add_argument("--force", action="store_true", help="Allow --output to overwrite --input.")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    if input_path.resolve() == output_path.resolve() and not args.force:
        raise SystemExit("Refusing to overwrite input Markdown. Use --force to allow this explicitly.")

    markdown = input_path.read_text(encoding="utf-8")
    result = clean_markdown(markdown, profile=args.profile, source_path=str(input_path))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(result.cleaned_markdown, encoding="utf-8")

    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(result.report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(result.report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
