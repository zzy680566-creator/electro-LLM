import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from eval_fulltext_qa import (
    answerability_hit,
    candidate_window_size,
    evidence_sufficiency_hit,
    gold_hit_at,
    gold_evidence_hit,
    normalized_evidence_tokens,
    route_question,
    validate_qa_items,
)


def test_answerability_hit_accepts_same_answer_alternate_wording():
    expected = "The gel was 1% agarose and four μg of each protein were loaded per well."
    top_details = [
        {
            "doi": "10.2198/jelectroph.69.17",
            "chunk_type": "figure_bundle_evidence",
            "text_preview": (
                "Figure 1A. 1% agarose native gel electrophoresis of BSA, IgG, LYZ. "
                "Four ug of each protein loaded per well."
            ),
            "normalized_quote_overlap": 0.72,
        }
    ]

    hit, reason = answerability_hit(expected, top_details, context_bound=True)

    assert hit is True
    assert reason == "expected_answer_token_coverage"


def test_normalized_evidence_tokens_adds_scientific_bilingual_aliases():
    expected_tokens = normalized_evidence_tokens("The unassigned peak before C is cystin.")
    answer_tokens = normalized_evidence_tokens("C峰之前的未分配峰对应的是胱氨酸。")

    assert "cystin" in expected_tokens
    assert "cystin" in answer_tokens


def test_score_like_token_coverage_accepts_bilingual_aliases():
    expected = "The unassigned peak appearing before peak C corresponds to cystin."
    answer = "C峰之前的未分配峰对应的是胱氨酸。"

    expected_tokens = normalized_evidence_tokens(expected)
    answer_tokens = normalized_evidence_tokens(answer)
    coverage = len(expected_tokens & answer_tokens) / len(expected_tokens)

    assert coverage >= 0.20


def test_answerability_hit_rejects_wrong_context_for_context_bound_question():
    expected = "Samples were IgG2/LDS 4X, IgG2/SDS 5X, IgG1/LDS 4X, IgG1/SDS 5X."
    top_details = [
        {
            "doi": "10.1002/elps.1150120914",
            "chunk_type": "figure_bundle_evidence",
            "text_preview": "Figure 1. PFGE separated DNA fragments in agarose inserts.",
            "normalized_quote_overlap": 0.80,
        }
    ]

    hit, reason = answerability_hit(expected, top_details, context_bound=True)

    assert hit is False
    assert reason == "insufficient_expected_answer_coverage"


def test_answerability_hit_accepts_chinese_answer_with_english_scientific_evidence():
    expected = "实验使用 1% agarose native gel electrophoresis；每孔加载 4 μg 的 BSA、IgG 和 LYZ。"
    top_details = [
        {
            "doi": "10.2198/jelectroph.69.17",
            "chunk_type": "method_evidence",
            "text_preview": (
                "1% agarose native gel electrophoresis of BSA, IgG (murine monoclonal), "
                "LYZ (lysozyme) using six different running buffers. Four μg of each protein "
                "were loaded per well."
            ),
            "normalized_quote_overlap": 1.0,
        }
    ]

    hit, reason = answerability_hit(expected, top_details, context_bound=True)

    assert hit is True
    assert reason == "expected_answer_token_coverage"


def test_answerability_hit_uses_text_for_eval_when_preview_is_truncated():
    expected = (
        "The toxic amino acid is ODAP and consuming 300-400 g/day for 2-4 months "
        "can cause paralysis of lower limbs."
    )
    top_details = [
        {
            "text_preview": "Grass pea is a grain legume crop.",
            "text_for_eval": (
                "Grass pea contains a toxic non-protein amino acid called ODAP. "
                "It can lead to neuro-lathyrism causing paralysis of lower limbs if consumed "
                "in high quantity (300-400 g/day) for continuous 2-4 months."
            ),
        }
    ]

    hit, reason = answerability_hit(expected, top_details, context_bound=False)

    assert hit is True
    assert reason == "expected_answer_token_coverage"


def test_answerability_hit_accepts_gold_equivalent_evidence():
    expected = "Lane 1 is FS, lane 4 is Fb1, and lane 6 is F."
    top_details = [
        {
            "text_preview": "Figure 2. (1)FS, (4)Fb1, (6)F.",
            "text_for_eval": "Figure 2. (1)FS, (4)Fb1, (6)F.",
            "exact_quote_hit": False,
            "normalized_quote_hit": False,
            "gold_evidence_hit": True,
        }
    ]

    hit, reason = answerability_hit(expected, top_details, context_bound=True)

    assert hit is True
    assert reason == "gold_evidence_hit"


def test_evidence_sufficiency_accepts_exact_quote_for_cross_language_answer():
    expected = "使用的天然琼脂糖凝胶的浓度为 1%，每个加样孔中加载了 4 微克的蛋白质。"
    top_details = [
        {
            "text_preview": "Section: A. BSA, IgG, and lysozyme",
            "text_for_eval": (
                "1% agarose native gel electrophoresis of BSA, IgG, LYZ. "
                "Four μg of each protein were loaded per well."
            ),
            "exact_quote_hit": True,
            "normalized_quote_hit": True,
            "normalized_quote_overlap": 1.0,
            "token_hit": True,
        }
    ]

    hit, reason = evidence_sufficiency_hit(expected, top_details, context_bound=True)

    assert hit is True
    assert reason == "exact_quote_hit"


def test_evidence_sufficiency_rejects_numeric_conflict():
    expected = "The sample used 4 ug of protein per well."
    top_details = [
        {
            "text_preview": "Forty ug of each protein were loaded per well.",
            "text_for_eval": "Forty ug of each protein were loaded per well.",
            "exact_quote_hit": False,
            "normalized_quote_hit": False,
            "normalized_quote_overlap": 0.95,
            "token_hit": True,
        }
    ]

    hit, reason = evidence_sufficiency_hit(expected, top_details, context_bound=True)

    assert hit is False
    assert reason == "number_conflict"


def test_evidence_sufficiency_reports_number_missing_when_no_wrong_number_appears():
    expected = "The Tris-acetate system operated at pH 7.0 and Tris-glycine operated at pH 8.8."
    top_details = [
        {
            "text_preview": (
                "Operation pH for Tris-acetate system is significantly lower than that of "
                "Tris-glycine, resulting in less gel-induced protein modifications."
            ),
            "text_for_eval": (
                "Operation pH for Tris-acetate system is significantly lower than that of "
                "Tris-glycine, resulting in less gel-induced protein modifications."
            ),
            "exact_quote_hit": False,
            "normalized_quote_hit": False,
            "normalized_quote_overlap": 0.67,
            "token_hit": True,
        }
    ]

    hit, reason = evidence_sufficiency_hit(expected, top_details, context_bound=False)

    assert hit is False
    assert reason == "number_missing"


def test_evidence_sufficiency_reports_number_conflict_when_wrong_number_appears():
    expected = "The Tris-acetate system operated at pH 7.0 and Tris-glycine operated at pH 8.8."
    top_details = [
        {
            "text_preview": "Tris-acetate operated at pH 6.0, while Tris-glycine operated at pH 9.8.",
            "text_for_eval": "Tris-acetate operated at pH 6.0, while Tris-glycine operated at pH 9.8.",
            "exact_quote_hit": False,
            "normalized_quote_hit": False,
            "normalized_quote_overlap": 0.67,
            "token_hit": True,
        }
    ]

    hit, reason = evidence_sufficiency_hit(expected, top_details, context_bound=False)

    assert hit is False
    assert reason == "number_conflict"


def test_evidence_sufficiency_accepts_high_overlap_when_number_is_missing():
    expected = "IgG1 showed an incorrect molecular weight of about 180 kDa instead of 150 kDa."
    top_details = [
        {
            "text_preview": "IgG1 incorrect molecular weight and multiple bands are corrected by Tris-acetate.",
            "text_for_eval": "IgG1 incorrect molecular weight and multiple bands are corrected by Tris-acetate.",
            "exact_quote_hit": False,
            "normalized_quote_hit": False,
            "normalized_quote_overlap": 0.91,
            "token_hit": True,
        }
    ]

    hit, reason = evidence_sufficiency_hit(expected, top_details, context_bound=True)

    assert hit is True
    assert reason == "high_normalized_quote_overlap"


def test_gold_evidence_hit_accepts_parent_table_for_gold_table_row():
    top_detail = {
        "chunk_id": "10.1002/elps.1150191015:fulltext:9",
        "canonical_chunk_id": "10.1002/elps.1150191015:fulltext:9",
    }

    assert gold_evidence_hit(
        ["10.1002/elps.1150191015:fulltext:9:table-row:001"],
        top_detail,
    )


def test_validate_qa_items_preserves_gold_chunk_ids():
    cleaned = validate_qa_items(
        [
            {
                "question": "Question?",
                "answer": "Answer.",
                "quote": "Quote.",
                "type": "table_numeric",
                "gold_chunk_ids": ["chunk:fulltext:9:table-row:001"],
            }
        ]
    )

    assert cleaned[0]["gold_chunk_ids"] == ["chunk:fulltext:9:table-row:001"]


def test_gold_evidence_hit_accepts_derived_row_for_gold_table_row():
    top_detail = {
        "chunk_id": "10.1021/ac049214f:fulltext:20:table-row:002:table-row:011",
        "canonical_chunk_id": "10.1021/ac049214f:fulltext:20:table-row:002",
    }

    assert gold_evidence_hit(
        ["10.1021/ac049214f:fulltext:20:table-row:002"],
        top_detail,
    )


def test_gold_evidence_hit_accepts_child_row_for_gold_parent():
    top_detail = {
        "chunk_id": "literature_record_001:fulltext:14:table-row:021",
        "canonical_chunk_id": "literature_record_001:fulltext:14",
    }

    assert gold_evidence_hit(
        ["literature_record_001:fulltext:14"],
        top_detail,
    )


def test_gold_hit_at_counts_parent_child_family_hits():
    top_details = [
        {"gold_evidence_hit": False},
        {"gold_evidence_hit": True},
        {"gold_evidence_hit": False},
    ]

    assert gold_hit_at(top_details, 1) is False
    assert gold_hit_at(top_details, 3) is True


def test_candidate_window_does_not_expand_for_removed_product_manual_layer():
    manual_profile = {"raw": "what gel percentages are available for nupage bis-tris gels"}
    open_profile = {"raw": "what is sds-page used for"}

    assert candidate_window_size(5, 30, manual_profile) == 30
    assert candidate_window_size(5, 30, open_profile) == 30


def test_evidence_sufficiency_accepts_gold_equivalent_chunk():
    expected = "The first average constant-voltage entry lists 132.8 s with 1.3% RSD."
    top_details = [
        {
            "text_preview": "Table row with 132.8 (1.3).",
            "text_for_eval": "Table row with 132.8 (1.3).",
            "exact_quote_hit": False,
            "normalized_quote_hit": False,
            "normalized_quote_overlap": 0.50,
            "token_hit": False,
            "gold_evidence_hit": True,
        }
    ]

    hit, reason = evidence_sufficiency_hit(expected, top_details, context_bound=True)

    assert hit is True
    assert reason == "gold_evidence_hit"

def test_route_question_extracts_english_figure_reference_for_unit_question():
    route = route_question(
        "In the upper part of Figure 2, what specific variables are plotted on the axes, "
        "and what is the unit used for mobility?"
    )

    assert route["route"] == "medium_anchor_first"
    assert route["constraint_strength"] == "medium"
    assert route["target_figure"] == "2"
    assert "figure_evidence" in route["evidence_types"]
