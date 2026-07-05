import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from eval_qwen_rag_generation import build_arg_parser, score_answer, write_report


def chunk(rank=1, text=""):
    return SimpleNamespace(
        rank=rank,
        chunk_id=f"chunk-{rank}",
        score=0.9,
        title="Example paper",
        metadata={"chunk_type": "method_evidence", "doi": "10.example/one"},
        text=text,
    )


def test_score_answer_marks_generated_answerability_and_sufficiency():
    item = {
        "question": "What gel and loading condition were used?",
        "answer": "The gel was 1% agarose and four ug of each protein were loaded per well.",
        "quote": "1% agarose native gel electrophoresis. Four ug of each protein loaded per well.",
        "type": "method_condition",
    }
    answer = "The experiment used a 1% agarose gel, with four ug of each protein loaded per well [1]."

    result = score_answer(item, answer, [chunk(text=item["quote"])], elapsed=1.0)

    assert result["generated_answerability_hit"] is True
    assert result["generated_evidence_sufficiency_hit"] is True
    assert result["wrong_refusal"] is False
    assert result["citation_support_hit"] is True


def test_arg_parser_supports_answer_modes():
    parser = build_arg_parser()

    default_args = parser.parse_args([])
    direct_args = parser.parse_args(["--answer-mode", "direct"])
    hybrid_args = parser.parse_args(["--answer-mode", "hybrid"])

    assert default_args.answer_mode == "full"
    assert direct_args.answer_mode == "direct"
    assert hybrid_args.answer_mode == "hybrid"


def test_score_answer_flags_wrong_refusal_when_retrieved_evidence_is_sufficient():
    item = {
        "question": "What voltage was used?",
        "answer": "The electrophoresis was run at 110 volts.",
        "quote": "The electrophoresis was run at 110 volts.",
        "type": "method_condition",
    }
    answer = "无法根据提供的证据回答该问题。"

    result = score_answer(item, answer, [chunk(text=item["quote"])], elapsed=1.0)

    assert result["retrieved_evidence_sufficiency_hit"] is True
    assert result["generated_answerability_hit"] is False
    assert result["wrong_refusal"] is True


def test_score_answer_does_not_flag_supported_answer_with_local_missing_note_as_refusal():
    item = {
        "question": "How many bands did the cultivars show?",
        "answer": "Nirmal and Prateek each showed 26 protein bands, while BIO L-212 (Ratan) showed 27 bands.",
        "quote": "Nirmal and Prateek showed 26 protein bands while 27 protein bands were found in BIO L-212 (Ratan).",
        "type": "method_condition",
    }
    answer = (
        "Nirmal and Prateek each showed 26 protein bands, while BIO L-212 (Ratan) showed "
        "27 bands [1]. Table 4 未提供具体的电泳条带数量信息。"
    )

    result = score_answer(item, answer, [chunk(text=item["quote"])], elapsed=1.0)

    assert result["generated_answerability_hit"] is True
    assert result["retrieved_evidence_sufficiency_hit"] is True
    assert result["wrong_refusal"] is False


def test_score_answer_requires_supported_cited_answer_content():
    item = {
        "question": "What voltage was used?",
        "answer": "The electrophoresis was run at 110 volts.",
        "quote": "The electrophoresis was run at 110 volts.",
        "type": "method_condition",
    }
    answer = "The electrophoresis was run at 220 volts [1]."

    result = score_answer(item, answer, [chunk(text=item["quote"])], elapsed=1.0)

    assert result["citation_count"] == 1
    assert result["citation_support_hit"] is False
    assert result["generated_evidence_sufficiency_hit"] is False


def test_write_report_includes_generated_metrics():
    report = Path("data/eval/test/qwen_generation_metrics_report.md")
    report.parent.mkdir(parents=True, exist_ok=True)
    if report.exists():
        report.unlink()
    results = [
        {
            "type": "method_condition",
            "question": "Q",
            "expected_answer": "A",
            "answer": "A [1]",
            "answer_token_coverage": 1.0,
            "expected_number_coverage": 1.0,
            "citation_count": 1,
            "generated_answerability_hit": True,
            "generated_evidence_sufficiency_hit": True,
            "citation_support_hit": True,
            "wrong_refusal": False,
        }
    ]

    write_report(
        report,
        results,
        SimpleNamespace(model="qwen3.5:9b", db="db.sqlite3", qa="QA.txt", top_k=5),
        elapsed=60.0,
    )

    text = report.read_text(encoding="utf-8")
    assert "Generated Answerability" in text
    assert "Wrong Refusal Rate" in text
    assert "Citation Support Rate" in text
