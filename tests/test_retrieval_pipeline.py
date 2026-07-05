import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))


def test_mainline_retrieval_uses_retrieval_eval_defaults(monkeypatch):
    import retrieval_pipeline

    calls = {}

    def fake_load_chunks(db_path):
        calls["db_path"] = db_path
        return [{"chunk_id": "chunk-1", "title": "T", "text": "evidence", "metadata": {}, "embedding": [1.0]}], {
            "dimensions": "1"
        }

    def fake_create_embedder(provider, dimensions):
        calls["provider"] = provider
        calls["dimensions"] = dimensions
        return object()

    def fake_evaluate_one(
        item,
        rows,
        embedder,
        top_k,
        candidate_k,
        token_threshold,
        vector_weight,
        keyword_weight,
        type_boosts,
        scope_routing,
        scope_doc_k,
    ):
        calls.update(
            {
                "item": item,
                "top_k": top_k,
                "candidate_k": candidate_k,
                "vector_weight": vector_weight,
                "keyword_weight": keyword_weight,
                "type_boosts": type_boosts,
                "scope_routing": scope_routing,
                "scope_doc_k": scope_doc_k,
            }
        )
        return SimpleNamespace(
            route={"route": "open_global", "constraint_strength": "none"},
            top_details=[
                {
                    "rank": 1,
                    "chunk_id": "chunk-1",
                    "title": "Paper",
                    "doi": "10.example/one",
                    "chunk_type": "method_evidence",
                    "section": "Methods",
                    "score": 0.9,
                    "base_score": 0.8,
                    "rerank_reasons": ["scope_preferred_type"],
                    "text_for_eval": "The evidence text.",
                }
            ],
        )

    monkeypatch.setattr(retrieval_pipeline, "load_chunks", fake_load_chunks)
    monkeypatch.setattr(retrieval_pipeline, "create_embedder", fake_create_embedder)
    monkeypatch.setattr(retrieval_pipeline, "evaluate_one", fake_evaluate_one)

    chunks, route = retrieval_pipeline.retrieve_mainline_chunks(
        "What was used?",
        Path("db.sqlite3"),
        provider="local-bge-m3",
        top_k=5,
    )

    assert route["route"] == "open_global"
    assert chunks[0].chunk_id == "chunk-1"
    assert chunks[0].text == "The evidence text."
    assert chunks[0].metadata["doi"] == "10.example/one"
    assert calls["candidate_k"] == 60
    assert calls["vector_weight"] == 0.7
    assert calls["keyword_weight"] == 0.3
    assert calls["scope_routing"] is True
    assert calls["scope_doc_k"] == 6
    assert calls["type_boosts"]["figure_context"] == 0.04


def test_qwen_generation_defaults_to_mainline_retrieval():
    import eval_qwen_rag_generation

    parser = eval_qwen_rag_generation.build_arg_parser()
    args = parser.parse_args([])

    assert args.retrieval_mode == "mainline"
    assert args.candidate_k == 60
    assert args.scope_routing == "on"


def test_rag_answer_defaults_to_mainline_with_simple_debug_mode():
    import rag_answer

    parser = rag_answer.build_arg_parser()
    args = parser.parse_args(["What was used?"])
    simple_args = parser.parse_args(["What was used?", "--retrieval-mode", "simple"])

    assert args.retrieval_mode == "mainline"
    assert simple_args.retrieval_mode == "simple"
    assert args.db == "data/vector/rag_mainline_literature_plus_thermofisher_20260703_bge.sqlite3"


def test_qwen_generation_uses_mainline_chunks_by_default(monkeypatch):
    import eval_qwen_rag_generation

    calls = {}
    expected_chunk = SimpleNamespace(chunk_id="mainline-1")

    def fake_mainline(**kwargs):
        calls.update(kwargs)
        return [expected_chunk], {"route": "open_global"}

    monkeypatch.setattr(eval_qwen_rag_generation, "retrieve_mainline_chunks", fake_mainline)
    args = eval_qwen_rag_generation.build_arg_parser().parse_args(["--db", "db.sqlite3"])

    chunks = eval_qwen_rag_generation.retrieve_generation_chunks("Question?", args)

    assert chunks == [expected_chunk]
    assert calls["candidate_k"] == 60
    assert calls["scope_routing"] is True


def test_qwen_generation_can_use_simple_retrieval_for_debug(monkeypatch):
    import eval_qwen_rag_generation

    calls = {}
    expected_chunk = SimpleNamespace(chunk_id="simple-1")

    def fake_simple(question, db_path, provider, top_k, retrieval_mode):
        calls["retrieval_mode"] = retrieval_mode
        return [expected_chunk]

    monkeypatch.setattr(eval_qwen_rag_generation, "retrieve_chunks", fake_simple)
    args = eval_qwen_rag_generation.build_arg_parser().parse_args(
        ["--db", "db.sqlite3", "--retrieval-mode", "simple"]
    )

    chunks = eval_qwen_rag_generation.retrieve_generation_chunks("Question?", args)

    assert chunks == [expected_chunk]
    assert calls["retrieval_mode"] == "simple"
