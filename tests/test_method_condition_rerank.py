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


def test_method_parameter_match_score_rewards_complete_gel_geometry_set():
    query = "one-dimensional SDS-PAGE gel slab thickness resolving gel stacking gel concentration height"
    complete = (
        "Then the protein samples were run through one-dimensional SDS-PAGE in a 1 mm thick gel slab "
        "(4% stacking gel = 2.5 cm height and 10% resolving gel = 5.5 cm height)."
    )
    recipe_only = (
        "Stacking (4%) and resolving (12%) gels were used for polyacrylamide gel electrophoresis. "
        "PAGE was conducted at 100 V until the dye reached the gel bottom."
    )

    complete_score, complete_reasons = method_parameter_match_score(
        query, complete, {"chunk_type": "method_evidence"}
    )
    recipe_score, recipe_reasons = method_parameter_match_score(
        query, recipe_only, {"chunk_type": "method_evidence"}
    )

    assert "method_parameter_complete_gel_geometry" in complete_reasons
    assert "method_parameter_complete_gel_geometry" not in recipe_reasons
    assert complete_score > recipe_score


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


def test_method_parameter_match_score_does_not_reward_gel_dimensions_for_detergent_temperature_question():
    query = (
        "向缓冲液中添加非离子型洗涤剂 Triton X-100 和离子型洗涤剂 SDS "
        "对电泳期间膜温度上升有什么影响"
    )
    unrelated = (
        "Then the protein samples were run through one-dimensional SDS-PAGE in a 1 mm thick gel slab "
        "(4% stacking gel = 2.5 cm height and 10% resolving gel = 5.5 cm height)."
    )

    score, reasons = method_parameter_match_score(query, unrelated, {"chunk_type": "method_evidence"})

    assert score == 0.0
    assert reasons == []


def test_method_parameter_match_score_rewards_query_parameter_coverage():
    query = (
        "For the electrophoresis setup, what spacer thickness, electrode distance, "
        "voltage, and prerun time were used: 2 mm, 8.4 cm, 7 V, and 6 min?"
    )
    complete = (
        "The gel cassette used 2 mm spacers and platinum electrodes separated by 8.4 cm. "
        "After filling the tank, 7 V was applied for a 6 min prerun."
    )
    partial = (
        "Electrophoresis used a gel cassette with platinum electrodes. "
        "The run was performed at 7 V after a short prerun."
    )

    complete_score, complete_reasons = method_parameter_match_score(
        query, complete, {"chunk_type": "method_evidence"}
    )
    partial_score, partial_reasons = method_parameter_match_score(
        query, partial, {"chunk_type": "method_evidence"}
    )

    assert complete_score > partial_score
    assert "method_parameter_query_unit_coverage" in complete_reasons
    assert "method_parameter_category_coverage" in complete_reasons
    assert "method_parameter_query_unit_coverage" not in partial_reasons


def test_second_stage_rerank_prefers_multi_parameter_coverage_chunk():
    query = (
        "For the electrophoresis setup, what spacer thickness, electrode distance, "
        "voltage, and prerun time were used: 2 mm, 8.4 cm, 7 V, and 6 min?"
    )
    complete = (
        "The gel cassette used 2 mm spacers and platinum electrodes separated by 8.4 cm. "
        "After filling the tank, 7 V was applied for a 6 min prerun."
    )
    partial = (
        "Electrophoresis used a gel cassette with platinum electrodes. "
        "The run was performed at 7 V after a short prerun."
    )

    complete_score, complete_reasons = second_stage_rerank_score(
        query, complete, {"chunk_type": "method_evidence"}, 0.50, 0.50, 0.20
    )
    partial_score, partial_reasons = second_stage_rerank_score(
        query, partial, {"chunk_type": "method_evidence"}, 0.54, 0.54, 0.20
    )

    assert complete_score > partial_score
    assert "method_parameter_query_unit_coverage" in complete_reasons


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


def test_method_rerank_prevents_parameter_hijacking():
    query = "What is the resolving mechanism of urea in the denaturing gel?"
    mechanism_results = (
        "The results show that urea disrupts hydrogen bonding and weakens secondary structure, "
        "which explains the denaturing gel resolving mechanism for unfolded protein species."
    )
    parameter_only_method = (
        "Samples were loaded on a 1 mm thick gel slab with a 2.5 cm stacking gel and "
        "a 5.5 cm resolving gel before electrophoresis."
    )

    results_score, results_reasons = second_stage_rerank_score(
        query, mechanism_results, {"chunk_type": "results"}, 0.53, 0.62, 0.24
    )
    method_score, method_reasons = second_stage_rerank_score(
        query, parameter_only_method, {"chunk_type": "method_evidence"}, 0.52, 0.50, 0.18
    )

    assert results_score > method_score
    assert "method_parameter_dimension_set" not in method_reasons


def test_buffer_recipe_question_promotes_table_row_evidence_across_figure_context():
    query = "According to Figure 2, what are the ingredients and pH of Buffer #2?"
    recipe_table = (
        "Table 1. Parameters of eLFA with Three Buffers | #2. 50 mM Tris-Cl, "
        "0.05% Triton X-100, 0.1% SDS, and 0.05% HEC, pH 8.2 |"
    )
    generic_caption = (
        "Figure 2. Performance of eLFA using various buffers. Buffer #2 showed "
        "background signal in the test strip image."
    )

    table_score, table_reasons = second_stage_rerank_score(
        query, recipe_table, {"chunk_type": "table_row_evidence"}, 0.50, 0.50, 0.20
    )
    caption_score, caption_reasons = second_stage_rerank_score(
        query, generic_caption, {"chunk_type": "figure_evidence", "figure_ref": "2"}, 0.50, 0.50, 0.20
    )

    assert table_score > caption_score
    assert "buffer_recipe_table_evidence" in table_reasons
    assert "buffer_recipe_table_evidence" not in caption_reasons


def test_entity_title_alignment_promotes_specific_method_context():
    query = "For the microfabricated DNA electrophoresis prerun, what buffer volume and voltage-time condition were used?"
    aligned = (
        "After gel formation, fresh TBE was added to each column tank. "
        "A short prerun was then applied before microfabricated DNA electrophoresis."
    )
    generic = (
        "DNA gel electrophoresis used a phosphate buffer and voltage gradient for a long run."
    )

    aligned_score, aligned_reasons = second_stage_rerank_score(
        query,
        aligned,
        {
            "chunk_type": "method_evidence",
            "title": "Microfabricated DNA electrophoresis chip with column tanks",
            "section": "Procedure for prerun after gel formation",
        },
        0.50,
        0.50,
        0.20,
    )
    generic_score, generic_reasons = second_stage_rerank_score(
        query,
        generic,
        {"chunk_type": "method_evidence", "title": "Agarose gel electrophoresis of DNA fragments"},
        0.54,
        0.54,
        0.20,
    )

    assert aligned_score > generic_score
    assert "entity_title_alignment" in aligned_reasons
    assert "entity_title_alignment" not in generic_reasons


def test_entity_title_alignment_ignores_generic_dna_fragment_terms():
    query = "For the DNA-fragment gel electrophoresis setup, what buffer, temperature, and electric field were used?"
    generic = "PAGE was carried out in cylindrical gels, 6 mm in diameter, using apparatus Model I."

    score, reasons = second_stage_rerank_score(
        query,
        generic,
        {
            "chunk_type": "method_evidence",
            "title": "Discontinuous buffer system for polyacrylamide and agarose gel electrophoresis of DNA fragments",
            "section": "2.3 PAGE",
        },
        0.50,
        0.50,
        0.20,
    )

    assert "entity_title_alignment" not in reasons


def test_entity_mismatch_penalizes_wrong_analyte_method_context():
    query = "For fluorescein CE-LIF, what capillary, laser wavelength, voltage, temperature, and injection duration were used?"
    fluorescein = (
        "Fluorescein CE-LIF used a fused-silica capillary, an Ar-ion laser, "
        "controlled temperature, voltage, and pressure injection."
    )
    eosin = (
        "Eosin CE-LIF used a laboratory-built instrument with capillary electrophoresis "
        "and laser-induced fluorescence detection."
    )

    fluorescein_score, fluorescein_reasons = second_stage_rerank_score(
        query,
        fluorescein,
        {"chunk_type": "method_evidence", "title": "Fluorescein CE-LIF detection method"},
        0.50,
        0.50,
        0.20,
    )
    eosin_score, eosin_reasons = second_stage_rerank_score(
        query,
        eosin,
        {"chunk_type": "method_evidence", "title": "Eosin CE-LIF detection method"},
        0.54,
        0.54,
        0.20,
    )

    assert fluorescein_score > eosin_score
    assert "entity_title_alignment" in fluorescein_reasons
    assert "entity_mismatch_penalty" in eosin_reasons


def test_material_entity_alignment_prefers_polyelectrolytes_over_microparticles():
    query = (
        "For size-based CZE of polyelectrolytes, what capillary dimensions, "
        "UV wavelength, injection, electric fields, and temperature were used?"
    )
    polyelectrolyte_method = (
        "Polyelectrolytes were separated by capillary zone electrophoresis using "
        "a fused-silica capillary, UV detection, pressure injection, electric fields, "
        "and controlled temperature."
    )
    microparticle_method = (
        "Sub-micrometer particles were separated by capillary zone "
        "electrophoresis using a fused-silica capillary, UV detection, pressure injection, "
        "electric fields, and controlled temperature."
    )

    polyelectrolyte_score, polyelectrolyte_reasons = second_stage_rerank_score(
        query,
        polyelectrolyte_method,
        {
            "chunk_type": "method_evidence",
            "title": "Size-based separation of polyelectrolytes by capillary zone electrophoresis",
        },
        0.50,
        0.50,
        0.20,
    )
    microparticle_score, microparticle_reasons = second_stage_rerank_score(
        query,
        microparticle_method,
        {
            "chunk_type": "method_evidence",
            "title": "Capillary zone electrophoresis of sub-um-sized particles",
        },
        0.54,
        0.54,
        0.20,
    )

    assert polyelectrolyte_score > microparticle_score
    assert "entity_title_alignment" in polyelectrolyte_reasons
    assert "entity_mismatch_penalty" in microparticle_reasons


def test_methods_chapter_purpose_question_prefers_procedure_purpose_text():
    query = "What purposes is the SDS-PAGE methods chapter procedure used for?"
    methods_chapter = (
        "Sodium dodecyl sulfate polyacrylamide gel electrophoresis (SDS-PAGE) is a technique "
        "used to move charged molecules through a gel matrix. This procedure is used to determine "
        "protein subunit composition, verify homogeneity of the protein sample, and purify proteins. "
        "In this unit, the protocol covers casting gels, preparing protein samples, staining, drying, "
        "and calculating molecular mass."
    )
    generic_sds_page = (
        "SDS-PAGE is used to separate proteins with relative molecular mass no smaller than 10 KD. "
        "The basic Laemmli SDS PAGE procedure is described here."
    )

    chapter_score, chapter_reasons = second_stage_rerank_score(
        query,
        methods_chapter,
        {
            "chunk_type": "abstract",
            "title": "SDS-Polyacrylamide Gel Electrophoresis (SDS-PAGE) of Proteins",
        },
        0.50,
        0.50,
        0.20,
    )
    generic_score, generic_reasons = second_stage_rerank_score(
        query,
        generic_sds_page,
        {"chunk_type": "abstract", "title": "Laemmli-SDS-PAGE"},
        0.54,
        0.54,
        0.20,
    )

    assert chapter_score > generic_score
    assert "document_type_alignment" in chapter_reasons
    assert "purpose_answer_alignment" in chapter_reasons
    assert "purpose_answer_alignment" not in generic_reasons


def test_explanation_question_prefers_causal_results_over_figure_bundle():
    query = "What explanation was proposed for the T7 concentration effect observed in agarose gel electrophoresis?"
    causal_results = (
        "The data indicate that the concentration effect observed for bacteriophage T7 is caused by "
        "adsorption of the tail fibers of T7 to agarose and saturation of binding sites."
    )
    figure_bundle = (
        "Figure 1a. The concentration effect is reduced in gels containing additives. "
        "The concentration effect occurs with bacteriophage T7."
    )

    results_score, results_reasons = second_stage_rerank_score(
        query,
        causal_results,
        {"chunk_type": "results", "title": "Agarose gel electrophoresis of bacteriophages"},
        0.50,
        0.50,
        0.20,
    )
    figure_score, figure_reasons = second_stage_rerank_score(
        query,
        figure_bundle,
        {"chunk_type": "figure_bundle_evidence", "title": "Agarose gel electrophoresis of bacteriophages"},
        0.54,
        0.54,
        0.20,
    )

    assert results_score > figure_score
    assert "causal_explanation_preference" in results_reasons
    assert "causal_explanation_preference" not in figure_reasons
