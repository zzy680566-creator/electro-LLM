#!/usr/bin/env python3
"""Redact vendor-specific FAQ records before enterprise RAG ingestion."""

from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


DEFAULT_RAW_IN = "data/raw/test/thermofisher_docsupport_electrophoresis_faq_api_pages1_28_dedup_raw.jsonl"
DEFAULT_CHUNKS_OUT = "data/processed/test/thermofisher_docsupport_electrophoresis_faq_redacted_chunks.jsonl"
DEFAULT_BRAND_REVIEW_OUT = "data/raw/test/thermofisher_docsupport_electrophoresis_faq_brand_risk_review.csv"
DEFAULT_VENDOR_DROP_OUT = "data/raw/test/thermofisher_docsupport_electrophoresis_faq_vendor_specific_drop.csv"

BRAND_REPLACEMENTS = [
    ("Thermo Fisher Scientific", "供应商"),
    ("Thermo Fisher", "供应商"),
    ("Thermo Scientific", "供应商"),
    ("Applied Biosystems", "供应商"),
    ("Invitrogen", "供应商"),
    ("PowerEase 300W电源", "电泳电源"),
    ("PowerEase 500电源", "电泳电源"),
    ("Bolt Bis-Tris Plus", "Bis-Tris 预制蛋白"),
    ("Bolt小型凝胶电泳槽", "小型垂直电泳槽"),
    ("Bolt 小型凝胶电泳槽", "小型垂直电泳槽"),
    ("Bolt", "小型垂直电泳系统"),
    ("NuPAGE Bis-Tris", "Bis-Tris 预制蛋白"),
    ("NuPAGE", "预制蛋白凝胶"),
    ("Native-PAGE", "非变性 PAGE"),
    ("NativePAGE", "非变性 PAGE"),
    ("PowerEase 300W", "电泳电源"),
    ("PowerEase 500", "电泳电源"),
    ("PowerEase", "电泳电源"),
    ("PowerBase", "预制凝胶电泳底座"),
    ("iBase", "预制凝胶电泳底座"),
    ("XCell SureLock Mini-Cell", "小型垂直电泳槽"),
    ("XCell4 SureLock Midi-Cell", "中型垂直电泳槽"),
    ("XCell4", "中型垂直电泳槽"),
    ("XCell II", "垂直电泳槽"),
    ("XCell", "垂直电泳槽"),
    ("SureLock", "垂直电泳槽"),
    ("ZOOM Dual Power Supply", "双输出电泳电源"),
    ("ZOOM", "双输出电泳电源"),
    ("E-PAGE", "预制 PAGE 凝胶系统"),
    ("E-Gel", "预制琼脂糖凝胶系统"),
    ("Novex", "预制凝胶"),
    ("SYBR Safe", "核酸凝胶染料"),
    ("SeeBlue", "蛋白预染标准品"),
    ("MagicMark", "蛋白分子量标准品"),
    ("Mini-Cell", "小型垂直电泳槽"),
]

BRAND_TERMS = [term for term, _ in BRAND_REPLACEMENTS]

STRICT_PRODUCT_BRAND_TERMS = [
    "AlexaFluor",
    "Bac-to-Bac",
    "Bio-Rad",
    "CloneWell",
    "KinaseMax",
    "Lumio",
    "Mini Gel Tank",
    "Mini Blot Module",
    "Neon",
    "Pro-Q Diamond",
    "Pro-Q Emerald",
    "Pro-Q",
    "PureLink",
    "RiboMinus",
    "RNAlater",
    "SilverQuest",
    "SilverXpress",
    "SizeSelect",
    "SureCast Glass Plates",
    "SureCast",
    "SYPRO Ruby",
]

PRODUCT_SUPPORT_INTENT_TERMS = [
    "can i purchase",
    "can i reuse",
    "can i run",
    "catalog number",
    "cat. no",
    "comes with",
    "compatible",
    "do you offer",
    "offer separately",
    "replacement part",
    "replacement parts",
    "reuse",
    "store all",
    "tolerance",
    "what comes with",
    "购买",
    "复用",
    "兼容",
    "替换部件",
    "配件",
    "单独提供",
    "耐受",
    "货号",
    "随附",
]

VENDOR_SPECIFIC_TERMS = {
    "兼容",
    "能否使用",
    "能否用于",
    "是否兼容",
    "可兼容",
    "购买",
    "替换部件",
    "配件",
    "提供",
    "停产",
    "库存",
    "货号",
    "报价",
    "价格",
    "是否含有",
    "推荐电泳时间",
}

GENERIC_TROUBLESHOOTING_TERMS = {
    "为什么",
    "原因",
    "问题",
    "停止",
    "关闭",
    "空载",
    "报警",
    "警报",
    "条带",
    "分辨率",
    "迁移",
    "失败",
    "不能电泳",
    "泄漏",
    "气泡",
    "拖尾",
    "弥散",
    "背景",
    "降解",
}


@dataclass(frozen=True)
class EnterpriseSafetyClassification:
    label: str
    score: float
    reasons: list[str]
    redacted_terms: list[str]


def main() -> None:
    args = parse_args()
    stats = run_sanitization(
        raw_in=Path(args.raw_in),
        chunks_out=Path(args.chunks_out),
        brand_risk_review_csv=Path(args.brand_risk_review_csv),
        vendor_specific_drop_csv=Path(args.vendor_specific_drop_csv),
    )
    print(
        "Sanitization complete: "
        f"raw_records={stats['raw_records']} redacted_chunks={stats['redacted_chunks']} "
        f"brand_risk_review={stats['brand_risk_review']} "
        f"vendor_specific_drop={stats['vendor_specific_drop']}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sanitize vendor FAQ records for enterprise-safe RAG.")
    parser.add_argument("--raw-in", default=DEFAULT_RAW_IN, help="Input raw FAQ JSONL from extract_thermofisher_faq.py.")
    parser.add_argument("--chunks-out", default=DEFAULT_CHUNKS_OUT, help="Enterprise-safe redacted chunks JSONL.")
    parser.add_argument("--brand-risk-review-csv", default=DEFAULT_BRAND_REVIEW_OUT, help="Brand-risk review CSV.")
    parser.add_argument("--vendor-specific-drop-csv", default=DEFAULT_VENDOR_DROP_OUT, help="Vendor-specific drop CSV.")
    return parser.parse_args()


def run_sanitization(
    *,
    raw_in: Path,
    chunks_out: Path,
    brand_risk_review_csv: Path,
    vendor_specific_drop_csv: Path,
) -> dict[str, int]:
    rows = read_jsonl(raw_in)
    chunks: list[dict] = []
    brand_review_rows: list[dict] = []
    vendor_drop_rows: list[dict] = []

    for row in rows:
        classification = classify_enterprise_safety(row)
        if classification.label in {"generic_keep", "redact_then_keep"}:
            chunk = sanitize_record(row, index=len(chunks) + 1, classification=classification)
            if chunk is None:
                brand_review_rows.append(review_row(row, classification, "redaction_failed_or_brand_terms_remain"))
            else:
                chunks.append(chunk)
        elif classification.label == "vendor_specific_drop":
            vendor_drop_rows.append(review_row(row, classification, "vendor_specific_drop"))
        else:
            brand_review_rows.append(review_row(row, classification, "brand_risk_review"))

    write_jsonl(chunks, chunks_out)
    write_csv(brand_review_rows, brand_risk_review_csv)
    write_csv(vendor_drop_rows, vendor_specific_drop_csv)
    return {
        "raw_records": len(rows),
        "redacted_chunks": len(chunks),
        "brand_risk_review": len(brand_review_rows),
        "vendor_specific_drop": len(vendor_drop_rows),
    }


def sanitize_record(
    record: dict,
    *,
    index: int,
    classification: EnterpriseSafetyClassification | None = None,
) -> dict | None:
    classification = classification or classify_enterprise_safety(record)
    if classification.label not in {"generic_keep", "redact_then_keep"}:
        return None

    question = clean_text(record.get("question"))
    answer = clean_text(record.get("answer"))
    redacted_question, question_terms = redact_vendor_terms(question)
    redacted_answer, answer_terms = redact_vendor_terms(answer)
    redacted_terms = dedupe_keep_order([*classification.redacted_terms, *question_terms, *answer_terms])
    text = f"问题：{redacted_question}\n回答：{redacted_answer}"

    if contains_brand_terms(text):
        return None

    source_id = source_id_from_url(record.get("url", ""))
    return {
        "chunk_id": f"thermofisher_docsupport_electrophoresis_faq_redacted:{index:06d}",
        "record_id": "thermofisher_docsupport_electrophoresis_faq_redacted",
        "source": "vendor_faq_redacted",
        "title": "电泳 FAQ（脱敏候选）",
        "text": text,
        "metadata": {
            "source_type": "vendor_faq_redacted",
            "domain": "enterprise_safe_troubleshooting",
            "knowledge_layer": "vendor_faq_redacted_candidate",
            "ingest_pipeline": "mainline_candidate_sanitized",
            "parser": "sanitize_vendor_faq_for_enterprise",
            "chunk_type": "troubleshooting",
            "language": "zh-CN",
            "enterprise_safety_label": classification.label,
            "enterprise_safety_score": classification.score,
            "enterprise_safety_reasons": classification.reasons,
            "redaction_applied": bool(redacted_terms),
            "redacted_terms": redacted_terms,
            "original_source_id": source_id,
            "original_filter_label": record.get("filter_label", ""),
            "original_filter_reasons": record.get("filter_reasons", []),
            "query": record.get("query", ""),
            "result_page": record.get("result_page", 0),
        },
    }


def classify_enterprise_safety(record: dict) -> EnterpriseSafetyClassification:
    question = clean_text(record.get("question"))
    answer = clean_text(record.get("answer"))
    text = f"{question} {answer}"
    redacted_terms = find_brand_terms(text)
    has_brand = bool(redacted_terms)
    strict_product_terms = find_strict_product_brand_terms(text)
    has_strict_product = bool(strict_product_terms)
    has_vendor_specific = any(term in text for term in VENDOR_SPECIFIC_TERMS)
    has_product_support_intent = has_product_support_intent_terms(text)
    has_troubleshooting = any(term in text for term in GENERIC_TROUBLESHOOTING_TERMS)
    original_label = clean_text(record.get("filter_label"))

    reasons: list[str] = []
    if has_strict_product:
        reasons.append("strict_product_brand_terms")
    if has_brand:
        reasons.append("vendor_specific_terms")
    if has_vendor_specific:
        reasons.append("compatibility_or_purchase_intent")
    if has_product_support_intent:
        reasons.append("product_support_intent")
    if has_troubleshooting:
        reasons.append("generic_troubleshooting_value")
    if original_label == "drop_product":
        reasons.append("source_drop_product")

    if original_label == "drop_product":
        label = "vendor_specific_drop"
        score = 0.95
    elif has_strict_product:
        label = "vendor_specific_drop"
        score = 0.96 if has_product_support_intent else 0.93
    elif has_brand and has_vendor_specific:
        label = "vendor_specific_drop"
        score = 0.92
    elif has_brand and has_troubleshooting:
        label = "redact_then_keep"
        score = 0.78
    elif has_brand:
        label = "brand_risk_review"
        score = 0.55
    elif has_vendor_specific:
        label = "brand_risk_review"
        score = 0.5
    else:
        label = "generic_keep"
        score = 0.86
        reasons.append("no_vendor_terms")

    return EnterpriseSafetyClassification(
        label=label,
        score=round(score, 4),
        reasons=dedupe_keep_order(reasons),
        redacted_terms=dedupe_keep_order([*redacted_terms, *strict_product_terms]),
    )


def redact_vendor_terms(text: str) -> tuple[str, list[str]]:
    redacted = clean_text(text)
    found: list[str] = find_brand_terms(redacted)
    for term, replacement in sorted(BRAND_REPLACEMENTS, key=lambda item: len(item[0]), reverse=True):
        pattern = brand_pattern(term)
        if pattern.search(redacted):
            redacted = pattern.sub(replacement, redacted)
    return normalize_redacted_text(redacted), dedupe_keep_order(found)


def find_brand_terms(text: str) -> list[str]:
    clean = clean_text(text)
    return dedupe_keep_order(term for term in BRAND_TERMS if brand_pattern(term).search(clean))


def find_strict_product_brand_terms(text: str) -> list[str]:
    clean = clean_text(text)
    return dedupe_keep_order(term for term in STRICT_PRODUCT_BRAND_TERMS if brand_pattern(term).search(clean))


def has_product_support_intent_terms(text: str) -> bool:
    clean = clean_text(text).lower()
    return any(term.lower() in clean for term in PRODUCT_SUPPORT_INTENT_TERMS)


def brand_pattern(term: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])", flags=re.IGNORECASE)


def normalize_redacted_text(text: str) -> str:
    text = clean_text(text)
    replacements = {
        "预制蛋白凝胶凝胶": "预制蛋白凝胶",
        "电泳电源电源": "电泳电源",
        "非变性 PAGE电泳": "非变性 PAGE 电泳",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return clean_text(text)


def contains_brand_terms(text: str) -> bool:
    return bool(find_brand_terms(text))


def review_row(record: dict, classification: EnterpriseSafetyClassification, action: str) -> dict:
    question, _ = redact_vendor_terms(record.get("question", ""))
    answer, _ = redact_vendor_terms(record.get("answer", ""))
    return {
        "enterprise_safety_label": classification.label,
        "enterprise_safety_score": classification.score,
        "enterprise_safety_reasons": ";".join(classification.reasons),
        "recommended_action": action,
        "original_source_id": source_id_from_url(record.get("url", "")),
        "redacted_terms": ";".join(classification.redacted_terms),
        "question": clean_text(record.get("question")),
        "answer_preview": clean_text(record.get("answer"))[:240],
        "redacted_question_preview": question[:240],
        "redacted_answer_preview": answer[:240],
        "original_filter_label": record.get("filter_label", ""),
        "original_filter_reasons": ";".join(record.get("filter_reasons", [])),
        "url": record.get("url", ""),
    }


def source_id_from_url(url: str) -> str:
    url = clean_text(url)
    return url.rsplit("#", 1)[-1] if "#" in url else url


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(rows: Iterable[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "enterprise_safety_label",
        "enterprise_safety_score",
        "enterprise_safety_reasons",
        "recommended_action",
        "original_source_id",
        "redacted_terms",
        "question",
        "answer_preview",
        "redacted_question_preview",
        "redacted_answer_preview",
        "original_filter_label",
        "original_filter_reasons",
        "url",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def clean_text(text: object) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def dedupe_keep_order(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        cleaned = clean_text(value)
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result


if __name__ == "__main__":
    main()
