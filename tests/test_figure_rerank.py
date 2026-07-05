from tools.vector_store import figure_query_entities
from tools.vector_store import figure_entity_match_score
from tools.vector_store import second_stage_rerank_score
from tools.vector_store import anchor_refs_for_candidate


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
        query, method_text, {"chunk_type": "method_evidence"}, 0.56, 0.62, 0.20
    )
    figure_score, figure_reasons = second_stage_rerank_score(
        query, figure_text, {"chunk_type": "figure_bundle_evidence", "figure_ref": "1a"}, 0.50, 0.54, 0.20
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


def test_figure_rerank_respects_semantic_mismatch():
    query = "Why is there a smear in lane 3 instead of clear bands?"
    semantic_results = (
        "The smear in lane 3 indicates partial sample degradation and overloaded protein, "
        "rather than clear bands from intact material."
    )
    mismatched_caption = (
        "Figure 3. Lane 3 shows the molecular marker and clear bands after routine staining."
    )

    results_score, results_reasons = second_stage_rerank_score(
        query, semantic_results, {"chunk_type": "results"}, 0.57, 0.68, 0.28
    )
    caption_score, caption_reasons = second_stage_rerank_score(
        query, mismatched_caption, {"chunk_type": "figure_bundle_evidence", "figure_ref": "3"}, 0.52, 0.50, 0.22
    )

    assert results_score > caption_score
    assert "figure_detail_completion_context" not in caption_reasons


def test_unit_definition_preference_rewards_mobility_unit_caption():
    query = (
        "In the upper part of Figure 2, what specific variables are plotted on the axes, "
        "and what is the unit used for mobility?"
    )
    unit_caption = (
        "Upper part of Figure 2: z/Rf and z/R0 are drawn against mobility in "
        "Tiselius units (TU = 1 x 10^-9 m^2 V^-1 s^-1)."
    )
    partial_caption = (
        "In the upper part of Figure 2, the quotients z/Rx are drawn against the "
        "mobilities together with regression lines."
    )

    unit_score, unit_reasons = second_stage_rerank_score(
        query, unit_caption, {"chunk_type": "figure_evidence", "figure_ref": "2"}, 0.50, 0.50, 0.20
    )
    partial_score, partial_reasons = second_stage_rerank_score(
        query, partial_caption, {"chunk_type": "figure_evidence", "figure_ref": "2"}, 0.52, 0.52, 0.20
    )

    assert unit_score > partial_score
    assert "unit_definition_preference" in unit_reasons
    assert "unit_definition_preference" not in partial_reasons


def test_figure_ref_alignment_penalizes_wrong_numbered_figure():
    query = "In Figure 4, what DNA-fragment size range is assigned to the PAGE resolution result?"
    figure4 = "Figure 4. Resolution by PAGE of DNA fragments in the size range of 8 to 587 bp."
    figure2 = "Figure 2. Resolution of DNA fragments in the size range of 72 to 23130 bp by PAGE."

    figure4_score, figure4_reasons = second_stage_rerank_score(
        query,
        figure4,
        {"chunk_type": "figure_evidence", "figure_ref": "4"},
        0.50,
        0.50,
        0.20,
    )
    figure2_score, figure2_reasons = second_stage_rerank_score(
        query,
        figure2,
        {"chunk_type": "figure_evidence", "figure_ref": "2"},
        0.54,
        0.54,
        0.20,
    )

    assert figure4_score > figure2_score
    assert "figure_entity_ref" in figure4_reasons
    assert "figure_entity_ref_mismatch" in figure2_reasons


def test_anchor_refs_for_candidate_extracts_table_number_from_chunk_id_and_metadata():
    refs = anchor_refs_for_candidate(
        "table",
        "Table row evidence for Band %.",
        {
            "chunk_id": "10.18805/ag.d-5364:pdf-table:3:row:027",
            "chunk_type": "pdf_table_row_evidence",
            "table_ref": "3",
        },
    )

    assert "3" in refs


def test_table_anchor_rerank_prefers_matching_numbered_table_id():
    query = "According to Table 3, which band has the highest Band %?"
    table3_text = "Row 27: Band no. 27, Mol. Wt. 12.6 kDa, Band % 18.4."
    table4_text = "Table 4. Total protein content for Prateek and BIO L 212."

    table3_score, table3_reasons = second_stage_rerank_score(
        query,
        table3_text,
        {"chunk_type": "pdf_table_row_evidence", "chunk_id": "10.example:pdf-table:3:row:027"},
        0.50,
        0.50,
        0.20,
    )
    table4_score, table4_reasons = second_stage_rerank_score(
        query,
        table4_text,
        {"chunk_type": "pdf_table_full_evidence", "chunk_id": "10.example:pdf-table:4:full"},
        0.56,
        0.56,
        0.20,
    )

    assert table3_score > table4_score
    assert "table_anchor_ref_match" in table3_reasons
    assert "table_anchor_ref_mismatch" in table4_reasons


def test_figure_anchor_rerank_prefers_matching_panel_from_metadata():
    query = "Based on Fig. 1A, what gel concentration and loading amount were used?"
    fig1a_text = "Figure 1A. 1% agarose native gel electrophoresis. Four ug of each protein loaded per well."
    fig2_text = "Figure 2. Mobility plotted against z/R0 in Tiselius units."

    fig1a_score, fig1a_reasons = second_stage_rerank_score(
        query,
        fig1a_text,
        {"chunk_type": "figure_bundle_evidence", "figure_ref": "1a"},
        0.50,
        0.50,
        0.20,
    )
    fig2_score, fig2_reasons = second_stage_rerank_score(
        query,
        fig2_text,
        {"chunk_type": "figure_bundle_evidence", "figure_ref": "2"},
        0.56,
        0.56,
        0.20,
    )

    assert fig1a_score > fig2_score
    assert "figure_anchor_ref_match" in fig1a_reasons
    assert "figure_anchor_ref_mismatch" in fig2_reasons
