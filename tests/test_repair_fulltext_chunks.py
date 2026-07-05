from tools.repair_fulltext_chunks import method_parameter_spans, repair_chunks


def test_method_parameter_spans_extracts_tris_ph_comparison():
    text = (
        "protein modifications (pH 7.0 for Tris-acetate compared to pH 8.8 in "
        "Tris-glycine). Skewed or distorted bands are some problems of the "
        "Tris-glycine system."
    )

    spans = method_parameter_spans(text)

    assert len(spans) == 1
    assert "pH 7.0 for Tris-acetate" in spans[0]
    assert "pH 8.8 in Tris-glycine" in spans[0]


def test_repair_reclassifies_abbreviation_chunk_with_method_ph_comparison():
    rows = [
        {
            "chunk_id": "paper:fulltext:7",
            "record_id": "paper",
            "source": "fulltext",
            "title": "Tris acetate comparison",
            "text": (
                "# Abbreviations\n\nSDS-PAGE Sodium Dodecyl Sulphate Polyacrylamide Gel "
                "Electrophoresis\n\nprotein modifications (pH 7.0 for Tris-acetate "
                "compared to pH 8.8 in Tris-glycine). Skewed or distorted bands are "
                "some problems of Tris-glycine system."
            ),
            "metadata": {
                "section": "Abbreviations",
                "chunk_type": "abbreviations",
                "visual_refs": {"image_links": [], "figure_captions": [], "table_captions": []},
            },
        }
    ]

    repaired = repair_chunks(rows)

    base = next(row for row in repaired if row["chunk_id"] == "paper:fulltext:7")
    evidence = [row for row in repaired if row["chunk_id"].startswith("paper:fulltext:7:method:")]

    assert base["metadata"]["chunk_type"] == "body"
    assert evidence
    assert "pH 7.0 for Tris-acetate" in evidence[0]["text"]
