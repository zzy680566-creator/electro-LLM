import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from validate_qa_benchmark import validate_items


def base_item(**overrides):
    item = {
        "id": "qa-001",
        "question": "What voltage was used for the electrophoresis run?",
        "answer": "The electrophoresis was run at 110 volts.",
        "quote": "The experiment used SDS-PAGE with 12% separating gel, 3% stacking gel, voltage 110 volts.",
        "doi": "10.example/one",
        "title": "Example electrophoresis paper",
        "gold_chunk_ids": ["chunk-1"],
        "source_chunk_type": "method_evidence",
        "type": "method_condition",
        "difficulty": "medium",
        "requires_table": False,
        "requires_figure": False,
        "answerable": True,
        "needs_review": False,
        "quality_notes": "",
    }
    item.update(overrides)
    return item


def test_validator_accepts_supported_item():
    chunks = {"chunk-1": {"text": base_item()["quote"], "doi": "10.example/one"}}

    result = validate_items([base_item()], chunks)

    assert result.valid_count == 1
    assert result.issue_count == 0


def test_validator_rejects_quote_not_in_gold_chunk():
    chunks = {"chunk-1": {"text": "A different sentence about SDS-PAGE.", "doi": "10.example/one"}}

    result = validate_items([base_item()], chunks)

    assert result.valid_count == 0
    assert result.issue_counts["quote_not_in_gold_chunk"] == 1


def test_validator_flags_answer_number_missing_from_quote():
    item = base_item(answer="The electrophoresis was run at 220 volts.")
    chunks = {"chunk-1": {"text": item["quote"], "doi": "10.example/one"}}

    result = validate_items([item], chunks)

    assert result.valid_count == 0
    assert result.issue_counts["answer_number_missing_from_quote"] == 1


def test_validator_flags_doi_limit_and_metadata_question():
    items = [
        base_item(id=f"qa-{index:03d}", question="What is the DOI of this paper?")
        for index in range(1, 5)
    ]
    chunks = {"chunk-1": {"text": items[0]["quote"], "doi": "10.example/one"}}

    result = validate_items(items, chunks, max_per_doi=3)

    assert result.issue_counts["doi_count_exceeds_limit"] == 1
    assert result.issue_counts["metadata_question"] == 4


def test_semantic_validator_rejects_banned_template_question():
    item = base_item(question="这段证据说明了什么核心事实？")
    chunks = {"chunk-1": {"text": item["quote"], "doi": "10.example/one"}}

    result = validate_items([item], chunks)

    assert result.valid_count == 0
    assert result.issue_counts["semantic_quality_fail"] >= 1
    assert "question_contains_banned_template" in result.semantic_by_id["qa-001"]


def test_semantic_validator_rejects_copied_long_answer():
    quote = (
        "The experiment used SDS-PAGE with 12% separating gel, 3% stacking gel, voltage 110 volts, "
        "and Coomassie blue staining after electrophoresis to visualize Lernaea protein bands."
    )
    item = base_item(answer=quote, quote=quote)
    chunks = {"chunk-1": {"text": quote, "doi": "10.example/one"}}

    result = validate_items([item], chunks)

    assert result.valid_count == 0
    assert "answer_copies_quote" in result.semantic_by_id["qa-001"]


def test_semantic_validator_checks_table_specificity():
    item = base_item(
        type="table_numeric",
        source_chunk_type="table",
        requires_table=True,
        question="Table 1 中相关数值信息是什么？",
    )
    chunks = {"chunk-1": {"text": item["quote"], "doi": "10.example/one"}}

    result = validate_items([item], chunks)

    assert result.valid_count == 0
    assert "table_numeric_missing_column_field" in result.semantic_by_id["qa-001"]


def test_semantic_validator_accepts_specific_figure_question():
    quote = (
        "Figure 3. Electrophoresis of samples in which protein concentration was determined by "
        "colloidal silver (lanes 1-4) or by the method of Bradford (lanes 5-8)."
    )
    item = base_item(
        question="In Figure 3, which lanes used colloidal silver and which lanes used Bradford?",
        answer="Lanes 1-4 used colloidal silver, while lanes 5-8 used Bradford.",
        quote=quote,
        type="figure_caption",
        source_chunk_type="figure_bundle_evidence",
        requires_figure=True,
    )
    chunks = {"chunk-1": {"text": quote, "doi": "10.example/one"}}

    result = validate_items([item], chunks)

    assert result.valid_count == 1
    assert result.issue_count == 0
