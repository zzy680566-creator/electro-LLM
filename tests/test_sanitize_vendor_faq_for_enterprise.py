import csv
import json
import shutil
import uuid
from pathlib import Path

from tools.sanitize_vendor_faq_for_enterprise import (
    BRAND_TERMS,
    classify_enterprise_safety,
    redact_vendor_terms,
    run_sanitization,
    sanitize_record,
)


def make_test_root() -> Path:
    root = Path("data/raw/test/sanitize_vendor_faq_for_enterprise") / uuid.uuid4().hex
    root.mkdir(parents=True)
    return root


def test_redact_vendor_terms_replaces_brand_terms_with_generic_lab_language():
    text = "PowerEase 300W电源在NativePAGE电泳期间可能显示空载并停止。"

    redacted, terms = redact_vendor_terms(text)

    assert "PowerEase" not in redacted
    assert "NativePAGE" not in redacted
    assert "电泳电源" in redacted
    assert "非变性 PAGE" in redacted
    assert {"PowerEase", "NativePAGE"}.issubset(set(terms))


def test_redact_vendor_terms_handles_hyphenated_native_page_and_standalone_nupage():
    text = "Native-PAGE电泳停止时，NuPAGE凝胶可能在电泳过程中形成气泡。"

    redacted, terms = redact_vendor_terms(text)

    assert "Native-PAGE" not in redacted
    assert "NuPAGE" not in redacted
    assert "Nativ预制" not in redacted
    assert "非变性 PAGE" in redacted
    assert "预制蛋白凝胶" in redacted
    assert {"Native-PAGE", "NuPAGE"}.issubset(set(terms))
    assert "E-PAGE" not in terms


def test_redact_vendor_terms_handles_xcell4_without_leaving_xcell_substring():
    text = "确保XCell4 垂直电泳槽组装体处于锁定位置。"

    redacted, terms = redact_vendor_terms(text)

    assert "XCell" not in redacted
    assert "XCell4" in terms
    assert "中型垂直电泳槽" in redacted


def test_classify_enterprise_safety_drops_vendor_specific_compatibility_questions():
    record = {
        "url": "https://www.thermofisher.cn/search/results#CN10921",
        "question": "Bolt Bis-Tris Plus凝胶能否使用XCell SureLock Mini-Cell进行电泳？",
        "answer": "Bolt Bis-Tris Plus凝胶不能与XCell SureLock Mini-Cell兼容。",
        "filter_label": "review",
        "filter_reasons": ["electrophoresis_terms"],
    }

    classification = classify_enterprise_safety(record)

    assert classification.label == "vendor_specific_drop"
    assert "vendor_specific_terms" in classification.reasons
    assert "compatibility_or_purchase_intent" in classification.reasons


def test_classify_enterprise_safety_strictly_drops_product_named_operation_questions():
    record = {
        "url": "https://www.thermofisher.cn/search/results#CN_PRODUCT",
        "question": "How do you suggest cleaning the Mini Gel Tank?",
        "answer": "Rinse the Mini Gel Tank with water and wipe it with a soft lint-free cloth.",
        "filter_label": "keep",
        "filter_reasons": ["electrophoresis_terms", "troubleshooting_terms"],
    }

    classification = classify_enterprise_safety(record)

    assert classification.label == "vendor_specific_drop"
    assert "strict_product_brand_terms" in classification.reasons


def test_classify_enterprise_safety_strictly_drops_product_support_questions_without_old_brand_terms():
    record = {
        "url": "https://www.thermofisher.cn/search/results#CN_SUPPORT",
        "question": "Can I reuse SureCast Glass Plates?",
        "answer": "The plates can be reused if they are not chipped or cracked.",
        "filter_label": "keep",
        "filter_reasons": ["electrophoresis_terms"],
    }

    classification = classify_enterprise_safety(record)

    assert classification.label == "vendor_specific_drop"
    assert "strict_product_brand_terms" in classification.reasons
    assert "product_support_intent" in classification.reasons


def test_sanitize_record_redacts_product_background_but_keeps_generic_troubleshooting_value():
    record = {
        "url": "https://www.thermofisher.cn/search/results#CN11016",
        "question": "我使用PowerEase 300W电源进行NativePAGE电泳时，电源在凝胶电泳中途关闭。问题出在哪里？",
        "answer": "在NativePAGE电泳期间，电流下降至低于1 mA很常见。PowerEase 300W电源会将此记录为空载错误并自动关闭。",
        "filter_label": "keep",
        "filter_reasons": ["electrophoresis_terms"],
        "query": "电泳",
        "result_page": 2,
    }

    sanitized = sanitize_record(record, index=1)

    assert sanitized is not None
    assert sanitized["metadata"]["enterprise_safety_label"] == "redact_then_keep"
    assert sanitized["metadata"]["redaction_applied"] is True
    assert "PowerEase" not in sanitized["text"]
    assert "NativePAGE" not in sanitized["text"]
    assert "电泳电源" in sanitized["text"]
    assert sanitized["metadata"]["original_source_id"] == "CN11016"


def test_run_sanitization_writes_redacted_chunks_risk_review_and_vendor_specific_drop():
    root = make_test_root()
    try:
        raw_path = root / "raw.jsonl"
        chunks_out = root / "redacted_chunks.jsonl"
        review_out = root / "brand_risk_review.csv"
        drop_out = root / "vendor_specific_drop.csv"
        rows = [
            {
                "url": "https://www.thermofisher.cn/search/results#CN11016",
                "question": "我使用PowerEase 300W电源进行NativePAGE电泳时，电源在凝胶电泳中途关闭。问题出在哪里？",
                "answer": "在NativePAGE电泳期间，电流下降至低于1 mA很常见。PowerEase 300W电源会将此记录为空载错误并自动关闭。",
                "filter_label": "keep",
                "filter_reasons": ["electrophoresis_terms"],
            },
            {
                "url": "https://www.thermofisher.cn/search/results#CN10921",
                "question": "Bolt Bis-Tris Plus凝胶能否使用XCell SureLock Mini-Cell进行电泳？",
                "answer": "Bolt Bis-Tris Plus凝胶不能与XCell SureLock Mini-Cell兼容。",
                "filter_label": "review",
                "filter_reasons": ["electrophoresis_terms"],
            },
            {
                "url": "https://www.thermofisher.cn/search/results#GENERIC1",
                "question": "凝胶电泳时条带距离过近怎么改进？",
                "answer": "建议延长电泳时间，或使用更适合目标分子量范围的凝胶浓度。",
                "filter_label": "keep",
                "filter_reasons": ["electrophoresis_terms"],
            },
        ]
        raw_path.write_text(
            "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
            encoding="utf-8",
        )

        stats = run_sanitization(
            raw_in=raw_path,
            chunks_out=chunks_out,
            brand_risk_review_csv=review_out,
            vendor_specific_drop_csv=drop_out,
        )

        chunk_rows = [json.loads(line) for line in chunks_out.read_text(encoding="utf-8").splitlines()]
        drop_rows = list(csv.DictReader(drop_out.open(encoding="utf-8-sig")))
        review_rows = list(csv.DictReader(review_out.open(encoding="utf-8-sig")))
        chunk_text = "\n".join(row["text"] for row in chunk_rows)

        assert stats == {
            "raw_records": 3,
            "redacted_chunks": 2,
            "brand_risk_review": 0,
            "vendor_specific_drop": 1,
        }
        assert len(chunk_rows) == 2
        assert len(drop_rows) == 1
        assert review_rows == []
        assert not any(term in chunk_text for term in BRAND_TERMS)
    finally:
        shutil.rmtree(root, ignore_errors=True)
