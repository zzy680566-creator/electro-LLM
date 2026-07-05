import pytest

from tools.annotate_evidence_layers import annotate_item, evidence_layer_counts
from tools.vector_store import query_profile, second_stage_rerank_score


def test_annotate_item_adds_multilayer_evidence_metadata():
    item = {
        "chunk_id": "example:1",
        "text": (
            "SDS-PAGE showed distorted smearing bands because the Tris-glycine "
            "system operated at high pH. Using Tris-acetate pH 6.0 corrected "
            "the band pattern."
        ),
        "metadata": {"chunk_type": "results"},
    }

    annotated = annotate_item(item)
    metadata = annotated["metadata"]

    assert set(metadata["evidence_layers"]) >= {"symptom", "cause", "fix", "parameter"}
    assert metadata["evidence_layer_scores"]["symptom"] > 0
    assert metadata["evidence_layer_scores"]["cause"] > 0
    assert metadata["evidence_layer_scores"]["fix"] > 0
    assert metadata["evidence_layer_scores"]["parameter"] > 0
    assert "evidence_layer_reasons" in metadata


def test_evidence_layer_counts_counts_multilabel_chunks():
    rows = [
        {"metadata": {"evidence_layers": ["symptom", "cause"]}},
        {"metadata": {"evidence_layers": ["fix"]}},
        {"metadata": {}},
    ]

    counts = evidence_layer_counts(rows)

    assert counts["symptom"] == 1
    assert counts["cause"] == 1
    assert counts["fix"] == 1
    assert counts["parameter"] == 0
    assert counts["unlabeled"] == 1


def test_query_profile_detects_troubleshooting_layers():
    profile = query_profile("SDS-PAGE 条带拖尾是什么原因，应该怎么排查和解决？")

    assert profile["query_layers"]["symptom"] > 0
    assert profile["query_layers"]["cause"] > 0
    assert profile["query_layers"]["fix"] > 0


def test_layer_rerank_boosts_matching_fix_evidence_without_parameter_hijack():
    query = "SDS-PAGE 条带拖尾怎么办？"
    fix_text = "Troubleshooting smearing bands: reduce voltage, desalt the sample, and change buffer."
    parameter_text = "Electrophoresis was performed with 10% gel, Tris buffer, pH 8.3, and 100 V for 60 min."

    fix_score, fix_reasons = second_stage_rerank_score(
        query,
        fix_text,
        {
            "chunk_type": "body",
            "evidence_layers": ["symptom", "fix"],
            "evidence_layer_scores": {"symptom": 0.8, "fix": 0.9, "cause": 0.0, "parameter": 0.0},
        },
        0.50,
        0.50,
        0.20,
    )
    parameter_score, parameter_reasons = second_stage_rerank_score(
        query,
        parameter_text,
        {
            "chunk_type": "method_evidence",
            "evidence_layers": ["parameter"],
            "evidence_layer_scores": {"symptom": 0.0, "fix": 0.0, "cause": 0.0, "parameter": 1.0},
        },
        0.50,
        0.50,
        0.20,
    )

    assert fix_score > parameter_score
    assert "layer_fix_match" in fix_reasons
    assert "layer_parameter_match" not in parameter_reasons


def test_topic_intent_rerank_boosts_matching_troubleshooting_chunk():
    query = "SDS-PAGE band smearing troubleshooting"
    tagged_text = "Troubleshooting SDS-PAGE smearing bands by reducing sample salt and changing buffer."
    untagged_text = "Capillary electrophoresis migration time was optimized with buffer additives."

    tagged_score, tagged_reasons = second_stage_rerank_score(
        query,
        tagged_text,
        {
            "chunk_type": "body",
            "topic_tags": ["SDS-PAGE"],
            "intent_tags": ["troubleshooting"],
            "evidence_layers": ["symptom", "fix"],
        },
        0.50,
        0.50,
        0.20,
    )
    untagged_score, untagged_reasons = second_stage_rerank_score(
        query,
        untagged_text,
        {
            "chunk_type": "body",
            "topic_tags": ["capillary-electrophoresis"],
            "intent_tags": ["optimization"],
            "evidence_layers": ["parameter"],
        },
        0.51,
        0.51,
        0.20,
    )

    assert tagged_score > untagged_score
    assert "topic_SDS-PAGE_match" in tagged_reasons
    assert "intent_troubleshooting_match" in tagged_reasons
    assert not any(reason.startswith("topic_") for reason in untagged_reasons)
