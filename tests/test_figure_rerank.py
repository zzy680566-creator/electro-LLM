from tools.vector_store import figure_query_entities
from tools.vector_store import figure_entity_match_score
from tools.vector_store import second_stage_rerank_score


def test_figure_query_entities_extracts_lane_and_buffer_terms():
    entities = figure_query_entities(
        "图1（Fig. 1）的图释指出，1号到4号泳道分别加载了 IgG2/LDS 4X、IgG2/SDS 5X、IgG1/LDS 4X、IgG1/SDS 5X？"
    )

    assert entities["figure_refs"] == {"1"}
    assert {"igg2", "igg1", "lds", "sds", "4x", "5x"}.issubset(entities["terms"])
    assert {"1", "2", "3", "4"}.issubset(entities["lane_numbers"])


def test_figure_query_entities_extracts_panel_and_protein_terms():
    entities = figure_query_entities(
        "根据图 1A (Fig. 1A)，1% agarose 中 BSA, IgG, LYZ 每孔加载多少微克？"
    )

    assert entities["figure_refs"] == {"1a"}
    assert {"bsa", "igg", "lyz", "agarose"}.issubset(entities["terms"])
    assert "1" in entities["numbers"]


def test_figure_entity_match_score_rewards_specific_lane_caption():
    query = "图1 Fig. 1 泳道1到4分别是 IgG2/LDS 4X, IgG2/SDS 5X, IgG1/LDS 4X, IgG1/SDS 5X"
    good = "Fig. 1. In all gels, samples were loaded according to this order: 1. IgG2/LDS 4X 2. IgG2/SDS 5X 3. IgG1/LDS 4X 4. IgG1/SDS 5X."
    bad = "Figure 1. PFGE separated DNA fragments in agarose inserts."

    good_score, good_reasons = figure_entity_match_score(query, good, {"figure_ref": "1"})
    bad_score, bad_reasons = figure_entity_match_score(query, bad, {"figure_ref": "1"})

    assert good_score >= 0.18
    assert "figure_entity_terms" in good_reasons
    assert "figure_lane_numbers" in good_reasons
    assert bad_score < good_score


def test_figure_entity_match_score_rewards_panel_specific_proteins():
    query = "Fig. 1A 1% agarose BSA IgG LYZ four μg per well"
    text = "Figure 1A. 1% agarose native gel electrophoresis of BSA, IgG, LYZ. Four μg of each protein were loaded per well."

    score, reasons = figure_entity_match_score(query, text, {"figure_ref": "1a"})

    assert score >= 0.16
    assert "figure_entity_terms" in reasons
    assert "figure_number_units" in reasons


def test_second_stage_rerank_prefers_entity_complete_figure_caption():
    query = "图1 Fig. 1 泳道1到4分别加载 IgG2/LDS 4X, IgG2/SDS 5X, IgG1/LDS 4X, IgG1/SDS 5X"
    good_text = "Fig. 1. In all gels, samples were loaded according to this order: 1. IgG2/LDS 4X 2. IgG2/SDS 5X 3. IgG1/LDS 4X 4. IgG1/SDS 5X."
    bad_text = "Figure 1. PFGE separated Cspl-digested fragments of DNA in agarose inserts."

    good_score, good_reasons = second_stage_rerank_score(
        query, good_text, {"chunk_type": "figure_evidence", "figure_ref": "1"}, 0.50, 0.50, 0.20
    )
    bad_score, bad_reasons = second_stage_rerank_score(
        query, bad_text, {"chunk_type": "figure_evidence", "figure_ref": "1"}, 0.55, 0.55, 0.20
    )

    assert good_score > bad_score
    assert "figure_entity_terms" in good_reasons


def test_figure_explanation_question_rewards_same_entity_results_text():
    query = "结合正文中对图 1B 结果的描述，为什么 IgG-1 和 IgG-2 几乎没有迁移，IgG-1 却向阳极迁移？"
    results_text = (
        "IgG-1 and IgG-2 showed little mobility because pH 8.3 was close to their pI values. "
        "IgG-1 migrated toward the anode due to its acidic pI of 7.2."
    )
    caption_text = "Figure 1B. Effects of running buffers on agarose native gel electrophoresis performance."

    results_score, results_reasons = second_stage_rerank_score(
        query, results_text, {"chunk_type": "results"}, 0.50, 0.50, 0.20
    )
    caption_score, caption_reasons = second_stage_rerank_score(
        query, caption_text, {"chunk_type": "figure_bundle_evidence", "figure_ref": "1b"}, 0.52, 0.52, 0.20
    )

    assert results_score > caption_score
    assert "figure_explanation_context" in results_reasons
    assert "figure_explanation_context" not in caption_reasons


def test_figure_detail_question_rewards_same_doi_method_text():
    query = "根据图 1A Fig. 1A，1% agarose 中 BSA IgG LYZ 每孔加载多少微克？"
    method_text = (
        "A. BSA, IgG, and lysozyme. 1% agarose native gel electrophoresis of BSA, IgG, LYZ. "
        "Four μg of each protein were loaded per well."
    )
    figure_text = (
        "Figure 1A. In 25 mM Tris/192 mM Gly buffer, BSA and IgG migrated toward the anode "
        "while LYZ moved toward the cathode."
    )

    method_score, method_reasons = second_stage_rerank_score(
        query, method_text, {"chunk_type": "method_evidence"}, 0.50, 0.50, 0.20
    )
    figure_score, figure_reasons = second_stage_rerank_score(
        query, figure_text, {"chunk_type": "figure_bundle_evidence", "figure_ref": "1a"}, 0.54, 0.54, 0.20
    )

    assert method_score > figure_score
    assert "figure_detail_completion_context" in method_reasons
    assert "figure_detail_completion_context" not in figure_reasons


def test_figure_detail_completion_requires_core_protein_entities():
    query = "根据图 1A Fig. 1A，1% agarose 中 BSA IgG LYZ 每孔加载多少微克？"
    target_text = (
        "1% agarose native gel electrophoresis of BSA, IgG, LYZ using six different running buffers. "
        "Four μg of each protein were loaded per well."
    )
    bsa_only_text = (
        "Figure 1A. Samples containing 200, 100, 50, 25, 12.5, 6.3, 3.1, 1.6, 0.8 and 0.4 ng "
        "of BSA were applied at positions 1-10. The loaded membrane was air dried before staining."
    )

    target_score, target_reasons = second_stage_rerank_score(
        query, target_text, {"chunk_type": "method_evidence"}, 0.50, 0.50, 0.20
    )
    bsa_score, bsa_reasons = second_stage_rerank_score(
        query, bsa_only_text, {"chunk_type": "figure_context", "figure_ref": "1a"}, 0.50, 0.50, 0.20
    )

    assert target_score > bsa_score
    assert "figure_detail_completion_context" in target_reasons
    assert "figure_detail_completion_context" not in bsa_reasons
