from tools.vector_store import figure_query_entities
from tools.vector_store import figure_entity_match_score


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
