from tools.eval_layered_probe import expected_layer_coverage, expected_term_hits, summarize_comparison


def test_expected_layer_coverage_counts_unique_expected_layers():
    details = [
        {"analysis_layers": ["symptom", "parameter"]},
        {"analysis_layers": ["cause"]},
        {"analysis_layers": ["symptom", "fix"]},
    ]

    coverage = expected_layer_coverage(["symptom", "cause", "fix"], details)

    assert coverage["matched_layers"] == ["cause", "fix", "symptom"]
    assert coverage["coverage"] == 1.0


def test_expected_term_hits_are_case_insensitive_and_deduped():
    details = [
        {"text_preview": "Smearing bands improved after changing to Tris-acetate buffer."},
        {"text_preview": "The buffer was Tris-Acetate."},
    ]

    hits = expected_term_hits(["smearing", "tris-acetate", "missing"], details)

    assert hits["matched_terms"] == ["smearing", "tris-acetate"]
    assert hits["coverage"] == 2 / 3


def test_summarize_comparison_reports_layered_delta():
    results = [
        {
            "baseline": {"layer_coverage": {"coverage": 0.3}, "term_hits": {"coverage": 0.5}},
            "layered": {"layer_coverage": {"coverage": 0.8}, "term_hits": {"coverage": 0.6}},
        },
        {
            "baseline": {"layer_coverage": {"coverage": 0.5}, "term_hits": {"coverage": 0.2}},
            "layered": {"layer_coverage": {"coverage": 0.5}, "term_hits": {"coverage": 0.4}},
        },
    ]

    summary = summarize_comparison(results)

    assert summary["questions"] == 2
    assert summary["layered_layer_wins"] == 1
    assert summary["baseline_layer_wins"] == 0
    assert summary["layered_term_wins"] == 2
