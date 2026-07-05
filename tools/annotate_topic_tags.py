#!/usr/bin/env python3
"""Annotate electrophoresis chunks with document and chunk topic/intent tags."""

from __future__ import annotations

import argparse
import collections
import csv
import json
import re
from pathlib import Path
from typing import Iterable


DEFAULT_CHUNKS = "data/processed/literature_marker_chunks_repaired.jsonl"
DEFAULT_OUT = "data/processed/literature_marker_chunks_tagged.jsonl"
DEFAULT_REPORT = "data/eval/layering/tag_distribution.md"
DEFAULT_TAGS_CSV = "data/fulltext/pdf_tags.csv"

TOPIC_RULES = {
    "SDS-PAGE": [
        r"\bsds[-\s]?page\b",
        r"\bsodium\s+dodecyl\s+sulfate\b",
        r"\blaemmli\b",
        r"\btris[-\s]?glycine\b",
        r"\btris[-\s]?acetate\b",
        r"\breducing\s+sds\b",
        r"\bnon[-\s]?reducing\s+sds\b",
    ],
    "PAGE-casting": [
        r"\bpolyacrylamide\b",
        r"\bacrylamide\b",
        r"\bbis[-\s]?acrylamide\b",
        r"\baps\b",
        r"\btemed\b",
        r"\bpolymeri[sz]ation\b",
        r"\bstacking\s+gel\b",
        r"\bresolving\s+gel\b",
        r"\bgel\s+casting\b",
    ],
    "Western-transfer": [
        r"\bwestern\s+blot\b",
        r"\belectrotransfer\b",
        r"\btransfer\s+buffer\b",
        r"\bpvdf\b",
        r"\bnitrocellulose\b",
        r"\bmembrane\s+transfer\b",
    ],
    "Native-PAGE": [
        r"\bnative\s+page\b",
        r"\bnative\s+gel\b",
        r"\bnondenaturing\s+page\b",
    ],
    "Blue-Native-PAGE": [
        r"\bblue\s+native\b",
        r"\bbn[-\s]?page\b",
        r"\bcoomassie\s+g[-\s]?250\b",
        r"\bprotein\s+complex(?:es)?\b",
    ],
    "IEF-2D": [
        r"\bisoelectric\s+focusing\b",
        r"\bief\b",
        r"\b2[-\s]?d(?:imensional)?\s+gel\b",
        r"\bipg\s+strip\b",
        r"\bampholyte\b",
        r"\bchaps\b",
        r"\burea\b",
    ],
    "staining-imaging": [
        r"\bstain(?:ing)?\b",
        r"\bdestain(?:ing)?\b",
        r"\bcoomassie\b",
        r"\bsilver\s+stain\b",
        r"\bfluorescen(?:t|ce)\b",
        r"\bimaging\b",
    ],
    "agarose-DNA": [
        r"\bagarose\b",
        r"\bdna\s+fragment(?:s)?\b",
        r"\bdna\s+separation\b",
        r"\bethidium\b",
        r"\btae\b",
        r"\btbe\b",
    ],
    "RNA-denaturing-gel": [
        r"\brna\b",
        r"\bformaldehyde\b",
        r"\bdenaturing\s+agarose\b",
        r"\brna\s+integrity\b",
    ],
    "PFGE": [
        r"\bpulsed[-\s]?field\b",
        r"\bpfge\b",
        r"\bchef\b",
        r"\bdna\s+plug(?:s)?\b",
        r"\bagarose\s+insert(?:s)?\b",
    ],
    "capillary-electrophoresis": [
        r"\bcapillary\s+electrophoresis\b",
        r"\bce[-\s]?sds\b",
        r"\belectroosmotic\b",
        r"\beof\b",
    ],
    "microchip-electrophoresis": [
        r"\bmicrochip\s+electrophoresis\b",
        r"\bmicrofabricated\b",
        r"\bmicrofluidic\b",
    ],
    "clinical-electrophoresis": [
        r"\bserum\s+protein\s+electrophoresis\b",
        r"\bimmunofixation\b",
        r"\bhemoglobin\s+electrophoresis\b",
        r"\bcerebrospinal\b",
        r"\bclinical\s+setting\b",
    ],
    "safety-SOP": [
        r"\bhigh\s+voltage\b",
        r"\belectric\s+shock\b",
        r"\bhazard(?:ous)?\b",
        r"\btoxicity\b",
        r"\bwaste\s+disposal\b",
        r"\bppe\b",
    ],
}

INTENT_RULES = {
    "protocol": [
        r"\bprotocol\b",
        r"\bprocedure\b",
        r"\bmethod(?:s)?\b",
        r"\bmaterials\s+and\s+methods\b",
        r"\bpreparation\b",
        r"\bperformed\b",
    ],
    "troubleshooting": [
        r"\btroubleshoot(?:ing)?\b",
        r"\bproblem(?:s)?\b",
        r"\bfail(?:ed|ure)?\b",
        r"\bsmear(?:ing)?\b",
        r"\bweak\s+bands?\b",
        r"\bno\s+bands?\b",
        r"\bhigh\s+background\b",
        r"\bsolution(?:s)?\b",
        r"\bcorrect(?:ed|ion)?\b",
    ],
    "optimization": [
        r"\boptimi[sz](?:e|ed|ation)\b",
        r"\bimprov(?:e|ed|ing|ement)\b",
        r"\beffect\s+of\b",
        r"\binfluence\s+of\b",
        r"\badjust(?:ed|ment)?\b",
    ],
    "comparison": [
        r"\bcompar(?:e|ed|ison)\b",
        r"\bversus\b",
        r"\bvs\.?\b",
        r"\bdifferent\s+(?:systems|conditions|methods)\b",
    ],
    "application": [
        r"\bapplication\b",
        r"\bcharacteri[sz]ation\b",
        r"\banalys(?:is|es)\b",
        r"\bidentification\b",
    ],
    "review": [
        r"\breview\b",
        r"\boverview\b",
        r"\bchapter\b",
        r"\bcurrent\s+protocols?\b",
    ],
    "safety": [
        r"\bsafety\b",
        r"\bhazard(?:ous)?\b",
        r"\btoxicity\b",
        r"\bwaste\s+disposal\b",
        r"\bppe\b",
        r"\bhigh\s+voltage\b",
    ],
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Annotate chunks with topic and intent tags.")
    parser.add_argument("--chunks", default=DEFAULT_CHUNKS)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--tags-csv", default=DEFAULT_TAGS_CSV)
    parser.add_argument("--report", default=DEFAULT_REPORT)
    args = parser.parse_args()

    rows = list(read_jsonl(Path(args.chunks)))
    overrides = read_tag_overrides(Path(args.tags_csv))
    annotated = annotate_rows(rows, overrides=overrides)
    write_jsonl(Path(args.out), annotated)
    write_report(Path(args.report), annotated, Path(args.chunks), Path(args.out))

    distribution = tag_distribution(annotated)
    print(f"Input chunks: {len(rows)}")
    for name, counts in distribution.items():
        print(name)
        for tag, count in counts.most_common():
            print(f"  {tag}: {count}")
    print(f"Wrote {args.out}")
    print(f"Report: {args.report}")


def annotate_rows(rows: list[dict], overrides: dict[str, dict] | None = None) -> list[dict]:
    overrides = overrides or {}
    document_tags = build_document_tags(rows, overrides)
    annotated = []
    for row in rows:
        item = dict(row)
        metadata = dict(row.get("metadata") or {})
        record_id = str(row.get("record_id") or "")
        doi = normalize_doi(metadata.get("doi") or "")
        doc_key = document_key(record_id, doi)
        doc_topic_tags = document_tags[doc_key]["document_topic_tags"]
        doc_intent_tags = document_tags[doc_key]["document_intent_tags"]

        text = combined_chunk_text(row, metadata)
        topic_tags = merge_tags(doc_topic_tags, classify_text(text, TOPIC_RULES))
        intent_tags = classify_text(text, INTENT_RULES)

        metadata["document_topic_tags"] = doc_topic_tags
        metadata["document_intent_tags"] = doc_intent_tags
        metadata["topic_tags"] = topic_tags
        metadata["intent_tags"] = intent_tags
        item["metadata"] = metadata
        annotated.append(item)
    return annotated


def build_document_tags(rows: list[dict], overrides: dict[str, dict]) -> dict[str, dict[str, list[str]]]:
    grouped_text: dict[str, list[str]] = collections.defaultdict(list)
    key_aliases: dict[str, set[str]] = collections.defaultdict(set)
    for row in rows:
        metadata = row.get("metadata") or {}
        record_id = str(row.get("record_id") or "")
        doi = normalize_doi(metadata.get("doi") or "")
        key = document_key(record_id, doi)
        key_aliases[key].update(alias_keys(record_id, doi, metadata))
        if len(grouped_text[key]) < 4:
            grouped_text[key].append(combined_chunk_text(row, metadata))

    result = {}
    for key, parts in grouped_text.items():
        text = "\n".join(parts)
        topic_tags = classify_text(text, TOPIC_RULES)
        intent_tags = classify_text(text, INTENT_RULES)
        for alias in key_aliases[key] | {key}:
            override = overrides.get(alias)
            if not override:
                continue
            topic_tags = merge_tags(topic_tags, override.get("document_topic_tags", []))
            intent_tags = merge_tags(intent_tags, override.get("document_intent_tags", []))
        result[key] = {
            "document_topic_tags": topic_tags,
            "document_intent_tags": intent_tags,
        }
    return result


def classify_text(text: str, rules: dict[str, list[str]]) -> list[str]:
    normalized = normalize_text(text)
    tags = []
    for tag, patterns in rules.items():
        if any(re.search(pattern, normalized, flags=re.I) for pattern in patterns):
            tags.append(tag)
    return tags


def combined_chunk_text(row: dict, metadata: dict) -> str:
    return "\n".join(
        str(part or "")
        for part in (
            row.get("title"),
            metadata.get("section"),
            metadata.get("chunk_type"),
            row.get("text"),
        )
    )


def tag_distribution(rows: Iterable[dict]) -> dict[str, collections.Counter]:
    distribution = {
        "document_topic_tags": collections.Counter(),
        "document_intent_tags": collections.Counter(),
        "topic_tags": collections.Counter(),
        "intent_tags": collections.Counter(),
    }
    seen_documents = set()
    for row in rows:
        metadata = row.get("metadata") or {}
        document_id = str(row.get("record_id") or metadata.get("doi") or row.get("chunk_id") or "")
        if document_id not in seen_documents:
            seen_documents.add(document_id)
            distribution["document_topic_tags"].update(metadata.get("document_topic_tags") or [])
            distribution["document_intent_tags"].update(metadata.get("document_intent_tags") or [])
        distribution["topic_tags"].update(metadata.get("topic_tags") or [])
        distribution["intent_tags"].update(metadata.get("intent_tags") or [])
    return distribution


def read_tag_overrides(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    overrides = {}
    with open_text(path, newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            topic_tags = parse_tag_list(row.get("document_topic_tags", ""))
            intent_tags = parse_tag_list(row.get("document_intent_tags", ""))
            override = {
                "document_topic_tags": topic_tags,
                "document_intent_tags": intent_tags,
            }
            for key in alias_keys(row.get("record_id", ""), row.get("doi", ""), row):
                overrides[key] = override
    return overrides


def parse_tag_list(value: object) -> list[str]:
    tags = []
    for part in re.split(r"[;,\|]", str(value or "")):
        tag = part.strip()
        if tag:
            tags.append(tag)
    return sorted(set(tags))


def merge_tags(*tag_lists: Iterable[str]) -> list[str]:
    merged = []
    seen = set()
    for tag_list in tag_lists:
        for tag in tag_list:
            if tag not in seen:
                seen.add(tag)
                merged.append(tag)
    return merged


def alias_keys(record_id: object, doi: object, metadata: dict) -> set[str]:
    keys = set()
    record_id_text = str(record_id or "").strip()
    doi_text = normalize_doi(doi)
    if record_id_text:
        keys.add(f"record:{record_id_text}")
    if doi_text:
        keys.add(f"doi:{doi_text}")
    for field in ("file_path", "raw_path"):
        value = str(metadata.get(field) or "").strip()
        if value:
            keys.add(f"path:{normalize_path(value)}")
    return keys


def document_key(record_id: str, doi: str) -> str:
    doi = normalize_doi(doi)
    if doi:
        return f"doi:{doi}"
    return f"record:{record_id}"


def normalize_doi(value: object) -> str:
    text = str(value or "").strip()
    text = re.sub(r"^https?://(dx\.)?doi\.org/", "", text, flags=re.I)
    text = re.sub(r"^doi:\s*", "", text, flags=re.I)
    match = re.search(r"10\.\d{4,9}/\S+", text, flags=re.I)
    return match.group(0).rstrip(".,;)]}").lower() if match else ""


def normalize_path(value: str) -> str:
    return str(Path(value)).replace("\\", "/").lower()


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "").lower())


def read_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_report(path: Path, rows: list[dict], source: Path, out: Path) -> None:
    distribution = tag_distribution(rows)
    lines = [
        "# Topic Tag Distribution",
        "",
        f"- Source: `{source}`",
        f"- Output: `{out}`",
        f"- Chunks: {len(rows)}",
        "",
    ]
    for name, counts in distribution.items():
        lines.extend([f"## {name}", "", "| Tag | Count |", "|---|---:|"])
        for tag, count in counts.most_common():
            lines.append(f"| `{tag}` | {count} |")
        if not counts:
            lines.append("| `(none)` | 0 |")
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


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


if __name__ == "__main__":
    main()
