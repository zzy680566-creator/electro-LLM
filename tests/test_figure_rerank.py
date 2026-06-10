from tools.vector_store import figure_query_entities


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
