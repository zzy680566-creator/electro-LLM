from tools.vector_store import method_parameter_match_score
from tools.vector_store import second_stage_rerank_score


def test_method_parameter_match_score_rewards_complete_sds_page_conditions():
    query = "one-dimensional SDS-PAGE gel slab thickness resolving gel stacking gel concentration height"
    good = (
        "Then the protein samples were run through one-dimensional SDS-PAGE in a 1 mm thick gel slab "
        "(4% stacking gel = 2.5 cm height and 10% resolving gel = 5.5 cm height)."
    )
    partial = "4-20% gradient resolving gels and 4% stacking gel were prepared."

    good_score, good_reasons = method_parameter_match_score(query, good, {"chunk_type": "method_evidence"})
    partial_score, partial_reasons = method_parameter_match_score(query, partial, {"chunk_type": "method_evidence"})

    assert good_score >= 0.18
    assert "method_parameter_units" in good_reasons
    assert "method_parameter_roles" in good_reasons
    assert good_score > partial_score


def test_method_parameter_match_score_rewards_ph_comparison_pair():
    query = "Tris-acetate Tris-glycine operating pH protein modifications"
    good = (
        "Operation pH for Tris-acetate system is significantly lower than that of Tris-glycine, "
        "resulting in less gel-induced protein modifications (pH 7.0 for Tris-acetate compared to "
        "pH 8.8 in Tris-glycine)."
    )
    partial = "Operation pH for Tris-acetate system is significantly lower than that of Tris-glycine."

    good_score, good_reasons = method_parameter_match_score(query, good, {"chunk_type": "body"})
    partial_score, partial_reasons = method_parameter_match_score(query, partial, {"chunk_type": "body"})

    assert good_score >= 0.12
    assert "method_parameter_ph_pair" in good_reasons
    assert good_score > partial_score


def test_method_parameter_match_score_does_not_reward_unrelated_units():
    query = "Tris-acetate Tris-glycine operating pH protein modifications"
    unrelated = "Electrophoresis was performed in a 1% agarose gel at 100 V for 40 min."

    score, reasons = method_parameter_match_score(query, unrelated, {"chunk_type": "method_evidence"})

    assert score == 0.0
    assert reasons == []


def test_second_stage_rerank_prefers_complete_sds_page_parameter_chunk():
    query = "one-dimensional SDS-PAGE gel slab thickness resolving gel stacking gel concentration height"
    good = (
        "Then the protein samples were run through one-dimensional SDS-PAGE in a 1 mm thick gel slab "
        "(4% stacking gel = 2.5 cm height and 10% resolving gel = 5.5 cm height)."
    )
    partial = "4-20% Gradient resolving gels and 4% Stacking gel were prepared."

    good_score, good_reasons = second_stage_rerank_score(
        query, good, {"chunk_type": "method_evidence"}, 0.50, 0.50, 0.20
    )
    partial_score, partial_reasons = second_stage_rerank_score(
        query, partial, {"chunk_type": "method_evidence"}, 0.54, 0.54, 0.20
    )

    assert good_score > partial_score
    assert "method_parameter_units" in good_reasons


def test_second_stage_rerank_prefers_complete_tris_ph_chunk():
    query = "Tris-acetate Tris-glycine operating pH protein modifications"
    good = (
        "Operation pH for Tris-acetate system is significantly lower than that of Tris-glycine, "
        "resulting in less gel-induced protein modifications (pH 7.0 for Tris-acetate compared to "
        "pH 8.8 in Tris-glycine)."
    )
    partial = "Operation pH for Tris-acetate system is significantly lower than that of Tris-glycine."

    good_score, good_reasons = second_stage_rerank_score(
        query, good, {"chunk_type": "body"}, 0.50, 0.50, 0.20
    )
    partial_score, partial_reasons = second_stage_rerank_score(
        query, partial, {"chunk_type": "body"}, 0.54, 0.54, 0.20
    )

    assert good_score > partial_score
    assert "method_parameter_ph_pair" in good_reasons
