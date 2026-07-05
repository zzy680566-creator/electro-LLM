#!/usr/bin/env python3
"""Batch-test local Ollama RAG answers against QA items."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from eval_fulltext_qa import (
    answerability_hit,
    evidence_sufficiency_hit,
    evaluate_one,
    load_chunks as load_vector_chunks,
    normalized_evidence_tokens,
    normalized_number_score,
    parse_type_boosts,
    preview_text,
    validate_qa_items,
)
from rag_answer import build_messages, build_short_evidence_messages, call_ollama_chat, retrieve_chunks, try_direct_answer
from retrieval_pipeline import (
    DEFAULT_CANDIDATE_K,
    DEFAULT_KEYWORD_WEIGHT,
    DEFAULT_SCOPE_DOC_K,
    DEFAULT_TYPE_BOOSTS,
    DEFAULT_VECTOR_WEIGHT,
    RetrievedChunk,
    retrieve_mainline_chunks,
)
from vector_store import create_embedder


DEFAULT_DB = "data/vector/fulltext_10pdf_bge_evidence.sqlite3"
DEFAULT_QA = "QA.txt"
DEFAULT_OUT = "data/eval/qwen35_rag_generation_results.jsonl"
DEFAULT_REPORT = "data/eval/qwen35_rag_generation_report.md"
DEFAULT_MODEL = "qwen3.5:9b"


def main() -> None:
    args = build_arg_parser().parse_args()

    qa_items = load_qa(Path(args.qa))
    if args.limit:
        qa_items = qa_items[: args.limit]

    results = []
    start_time = time.time()
    generation_retriever = build_generation_retriever(args)
    for index, item in enumerate(qa_items, start=1):
        question = item["question"]
        item_start = time.time()
        print(f"[{index}/{len(qa_items)}] {preview_text(question, 90)}", flush=True)
        chunks = retrieve_generation_chunks(question, args, generation_retriever)
        answer, answer_mode_used = generate_answer(question, chunks, args)
        elapsed = time.time() - item_start
        result = score_answer(item, answer, chunks, elapsed)
        result["answer_mode"] = answer_mode_used
        results.append(result)
        write_results(Path(args.out), results)
        print(
            "    "
            f"answer_tokens={result['answer_token_coverage']:.3f} "
            f"numbers={result['expected_number_coverage']:.3f} "
            f"citations={result['citation_count']} "
            f"{elapsed:.1f}s",
            flush=True,
        )

    write_report(Path(args.report), results, args, time.time() - start_time)
    print(f"Results: {args.out}")
    print(f"Report: {args.report}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run all QA questions through local qwen RAG generation.")
    parser.add_argument("--qa", default=DEFAULT_QA, help="QA file.")
    parser.add_argument("--db", default=DEFAULT_DB, help="SQLite vector DB.")
    parser.add_argument("--provider", default="local-bge-m3", choices=["hash", "openai-compatible", "local-bge-m3"])
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model name.")
    parser.add_argument("--ollama-url", default="http://localhost:11434", help="Ollama base URL.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--context-chars", type=int, default=1400)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--max-tokens", type=int, default=900)
    parser.add_argument(
        "--answer-mode",
        choices=["full", "short", "direct", "hybrid"],
        default="full",
        help=(
            "full keeps the original full-chunk prompt; short uses extracted evidence sentences; "
            "direct answers safe fact/table questions without Ollama and falls back to short evidence; "
            "hybrid answers safe direct/template questions first and falls back to the full prompt."
        ),
    )
    parser.add_argument("--limit", type=int, default=0, help="Limit questions for smoke testing. 0 means all.")
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--report", default=DEFAULT_REPORT)
    parser.add_argument("--retrieval-mode", choices=["mainline", "simple"], default="mainline")
    parser.add_argument("--candidate-k", type=int, default=DEFAULT_CANDIDATE_K)
    parser.add_argument("--vector-weight", type=float, default=DEFAULT_VECTOR_WEIGHT)
    parser.add_argument("--keyword-weight", type=float, default=DEFAULT_KEYWORD_WEIGHT)
    parser.add_argument("--type-boosts", default=DEFAULT_TYPE_BOOSTS)
    parser.add_argument("--scope-routing", choices=["on", "off"], default="on")
    parser.add_argument("--scope-doc-k", type=int, default=DEFAULT_SCOPE_DOC_K)
    return parser


class CachedMainlineRetriever:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.rows, self.info = load_vector_chunks(Path(args.db))
        dimensions = int(self.info.get("dimensions") or 384)
        self.embedder = create_embedder(args.provider, dimensions=dimensions)
        self.type_boosts = parse_type_boosts(args.type_boosts)

    def retrieve(self, question: str) -> list[RetrievedChunk]:
        result = evaluate_one(
            {
                "question": question,
                "answer": "",
                "quote": "",
                "type": "",
            },
            self.rows,
            self.embedder,
            self.args.top_k,
            self.args.candidate_k,
            0.55,
            self.args.vector_weight,
            self.args.keyword_weight,
            self.type_boosts,
            self.args.scope_routing == "on",
            self.args.scope_doc_k,
        )
        return [chunk_from_detail(detail) for detail in result.top_details]


def build_generation_retriever(args: argparse.Namespace):
    if args.retrieval_mode == "mainline":
        return CachedMainlineRetriever(args)
    return None


def chunk_from_detail(detail: dict) -> RetrievedChunk:
    metadata = {
        "doi": detail.get("doi", ""),
        "chunk_type": detail.get("chunk_type", ""),
        "section": detail.get("section", ""),
    }
    return RetrievedChunk(
        rank=int(detail.get("rank") or 0),
        score=float(detail.get("score") or 0.0),
        base_score=float(detail.get("base_score") or 0.0),
        vector_score=float(detail.get("vector_score") or 0.0),
        keyword_score=float(detail.get("keyword_score") or 0.0),
        rerank_reasons=list(detail.get("rerank_reasons") or []),
        chunk_id=str(detail.get("chunk_id") or ""),
        title=str(detail.get("title") or ""),
        text=str(detail.get("text_for_eval") or detail.get("text_preview") or ""),
        metadata=metadata,
    )


def generate_answer(question: str, chunks: list, args: argparse.Namespace) -> tuple[str, str]:
    if args.answer_mode == "hybrid":
        direct_answer = try_direct_answer(question, chunks)
        if direct_answer:
            return direct_answer.strip(), "direct"
        messages = build_messages(question, chunks, context_chars=args.context_chars)
        return call_ollama_chat(
            base_url=args.ollama_url,
            model=args.model,
            messages=messages,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            think=False,
        ).strip(), "full_fallback"
    if args.answer_mode == "direct":
        direct_answer = try_direct_answer(question, chunks)
        if direct_answer:
            return direct_answer.strip(), "direct"
        messages = build_short_evidence_messages(question, chunks)
        return call_ollama_chat(
            base_url=args.ollama_url,
            model=args.model,
            messages=messages,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            think=False,
        ).strip(), "short_fallback"
    if args.answer_mode == "short":
        messages = build_short_evidence_messages(question, chunks)
        return call_ollama_chat(
            base_url=args.ollama_url,
            model=args.model,
            messages=messages,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            think=False,
        ).strip(), "short"
    messages = build_messages(question, chunks, context_chars=args.context_chars)
    return call_ollama_chat(
        base_url=args.ollama_url,
        model=args.model,
        messages=messages,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        think=False,
    ).strip(), "full"


def retrieve_generation_chunks(question: str, args: argparse.Namespace, generation_retriever=None) -> list:
    if args.retrieval_mode == "simple":
        return retrieve_chunks(question, Path(args.db), args.provider, args.top_k, retrieval_mode="simple")
    if generation_retriever is not None:
        return generation_retriever.retrieve(question)
    chunks, _route = retrieve_mainline_chunks(
        question=question,
        db_path=Path(args.db),
        provider=args.provider,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        vector_weight=args.vector_weight,
        keyword_weight=args.keyword_weight,
        type_boosts=args.type_boosts,
        scope_routing=args.scope_routing == "on",
        scope_doc_k=args.scope_doc_k,
    )
    return chunks


def load_qa(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8-sig")
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return validate_qa_items(parsed)
        if isinstance(parsed, dict):
            return validate_qa_items([parsed])
    except json.JSONDecodeError:
        pass

    items = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            items = []
            break
        if isinstance(value, dict):
            items.append(value)
    if items:
        return validate_qa_items(items)

    starts = [match.start() for match in re.finditer(r'"question"\s*:', text)]
    loose_items = []
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else len(text)
        block = text[start:end]
        loose_items.append(
            {
                "question": extract_loose_field(block, "question"),
                "answer": extract_loose_field(block, "answer"),
                "quote": extract_loose_field(block, "quote"),
                "type": extract_loose_field(block, "type"),
            }
        )
    return validate_qa_items(loose_items)


def extract_loose_field(block: str, field: str) -> str:
    match = re.search(rf'"{re.escape(field)}"\s*:\s*"', block)
    if not match:
        return ""
    start = match.end()
    next_field = re.search(r'"\s*,\s*"(question|answer|quote|type)"\s*:', block[start:], flags=re.S)
    next_object = re.search(r'"\s*[,}]', block[start:], flags=re.S)
    candidates = [m.start() for m in [next_field, next_object] if m]
    end = start + min(candidates) if candidates else len(block)
    value = block[start:end]
    value = re.sub(r'"\s*,?\s*$', "", value.strip(), flags=re.S)
    value = value.replace("\\n", "\n").replace('\\"', '"').replace("\\/", "/")
    return re.sub(r"\s+", " ", value).strip(" \t\r\n,")


def score_answer(item: dict, answer: str, chunks: list, elapsed: float) -> dict:
    expected = item.get("answer", "")
    expected_tokens = normalized_evidence_tokens(expected)
    answer_tokens = normalized_evidence_tokens(answer)
    token_coverage = len(expected_tokens & answer_tokens) / len(expected_tokens) if expected_tokens else 0.0
    number_coverage = normalized_number_score(expected, answer)
    citations = re.findall(r"\[(\d+)\]", answer)
    answer_detail = [{"text_for_eval": answer, "text_preview": answer}]
    generated_answerability, generated_answerability_reason = answerability_hit(
        expected,
        answer_detail,
        context_bound=True,
    )
    generated_sufficiency, generated_sufficiency_reason = evidence_sufficiency_hit(
        expected,
        answer_detail,
        context_bound=True,
    )
    top_details = chunk_details_for_eval(chunks)
    retrieved_sufficiency, retrieved_sufficiency_reason = evidence_sufficiency_hit(
        expected,
        top_details,
        context_bound=True,
    )
    cited_details = cited_chunk_details(chunks, citations)
    citation_support, citation_support_reason = citation_support_hit(answer, cited_details)
    refusal = is_refusal_answer(answer)
    return {
        "question": item.get("question", ""),
        "type": item.get("type", ""),
        "expected_answer": expected,
        "evidence_quote": item.get("quote", ""),
        "answer": answer,
        "answer_token_coverage": round(token_coverage, 6),
        "expected_number_coverage": round(number_coverage, 6),
        "citation_count": len(citations),
        "citations": citations,
        "generated_answerability_hit": generated_answerability,
        "generated_answerability_reason": generated_answerability_reason,
        "generated_evidence_sufficiency_hit": generated_sufficiency,
        "generated_evidence_sufficiency_reason": generated_sufficiency_reason,
        "retrieved_evidence_sufficiency_hit": retrieved_sufficiency,
        "retrieved_evidence_sufficiency_reason": retrieved_sufficiency_reason,
        "citation_support_hit": citation_support,
        "citation_support_reason": citation_support_reason,
        "wrong_refusal": bool(refusal and retrieved_sufficiency and not generated_answerability),
        "elapsed_seconds": round(elapsed, 6),
        "top_chunks": [
            {
                "rank": chunk.rank,
                "chunk_id": chunk.chunk_id,
                "chunk_type": chunk.metadata.get("chunk_type", ""),
                "score": round(chunk.score, 6),
                "title": chunk.title,
                "doi": chunk.metadata.get("doi", ""),
            }
            for chunk in chunks
        ],
    }


def chunk_details_for_eval(chunks: list) -> list[dict]:
    return [
        {
            "rank": chunk.rank,
            "chunk_id": chunk.chunk_id,
            "chunk_type": chunk.metadata.get("chunk_type", ""),
            "doi": chunk.metadata.get("doi", ""),
            "text_for_eval": chunk.text,
            "text_preview": preview_text(chunk.text, 900),
        }
        for chunk in chunks
    ]


def cited_chunk_details(chunks: list, citations: list[str]) -> list[dict]:
    cited_ranks = {int(value) for value in citations if value.isdigit()}
    return [detail for detail in chunk_details_for_eval(chunks) if int(detail["rank"]) in cited_ranks]


def citation_support_hit(expected_answer: str, cited_details: list[dict]) -> tuple[bool, str]:
    if not cited_details:
        return False, "no_citations"
    return evidence_sufficiency_hit(strip_citation_markers(expected_answer), cited_details, context_bound=True)


def strip_citation_markers(text: str) -> str:
    return re.sub(r"\[\d+\]", " ", text)


def is_refusal_answer(answer: str) -> bool:
    normalized = re.sub(r"\s+", "", answer.lower())
    if re.search(r"无法.{0,20}回答|不能.{0,20}回答|证据.{0,12}不足|资料.{0,12}不足", normalized):
        return True
    refusal_patterns = [
        "无法回答",
        "不能回答",
        "无法确定",
        "不能确定",
        "证据不足",
        "资料不足",
        "未提供",
        "没有提供",
        "notenoughinformation",
        "insufficientevidence",
        "cannotanswer",
    ]
    return any(pattern in normalized for pattern in refusal_patterns)


def write_results(path: Path, results: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for result in results:
            file.write(json.dumps(result, ensure_ascii=False) + "\n")


def write_report(path: Path, results: list[dict], args: argparse.Namespace, elapsed: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    total = len(results)
    avg_token = sum(result["answer_token_coverage"] for result in results) / total if total else 0.0
    avg_number = sum(result["expected_number_coverage"] for result in results) / total if total else 0.0
    cited = sum(1 for result in results if result["citation_count"] > 0)
    strong = sum(
        1
        for result in results
        if result["answer_token_coverage"] >= 0.65 and result["expected_number_coverage"] >= 0.8
    )
    generated_answerable = sum(1 for result in results if result.get("generated_answerability_hit"))
    generated_sufficient = sum(1 for result in results if result.get("generated_evidence_sufficiency_hit"))
    citation_supported = sum(1 for result in results if result.get("citation_support_hit"))
    wrong_refusals = sum(1 for result in results if result.get("wrong_refusal"))
    lines = [
        "# Qwen RAG Generation Evaluation",
        "",
        f"- Model: `{args.model}`",
        f"- DB: `{args.db}`",
        f"- QA: `{args.qa}`",
        f"- Questions: {total}",
        f"- Top-k: {args.top_k}",
        f"- Elapsed: {elapsed / 60:.1f} min",
        "",
        "## Summary",
        "",
        "| Metric | Result |",
        "|---|---:|",
        f"| Avg expected-answer token coverage | {avg_token:.1%} |",
        f"| Avg expected-number coverage | {avg_number:.1%} |",
        f"| Answers with citations | {cited}/{total} = {cited / total:.1%} |",
        f"| Auto-strong answers | {strong}/{total} = {strong / total:.1%} |",
        f"| Generated Answerability | {generated_answerable}/{total} = {generated_answerable / total:.1%} |",
        f"| Generated Evidence Sufficiency | {generated_sufficient}/{total} = {generated_sufficient / total:.1%} |",
        f"| Citation Support Rate | {citation_supported}/{total} = {citation_supported / total:.1%} |",
        f"| Wrong Refusal Rate | {wrong_refusals}/{total} = {wrong_refusals / total:.1%} |",
        "",
        "Auto-strong means expected-answer token coverage >= 65% and expected-number coverage >= 80%.",
        "Generated Answerability and Generated Evidence Sufficiency evaluate the model answer itself, not only retrieved Top5 evidence.",
        "Citation Support Rate requires cited chunks to support the expected answer; Wrong Refusal means retrieved evidence was sufficient but the model refused or claimed insufficient evidence.",
        "",
        "## Low Coverage Cases",
        "",
    ]
    lows = sorted(results, key=lambda result: (result["answer_token_coverage"], result["expected_number_coverage"]))
    for index, result in enumerate(lows[:12], start=1):
        lines.extend(
            [
                f"### Case {index}",
                "",
                f"- Type: `{result['type']}`",
                f"- Token coverage: `{result['answer_token_coverage']:.3f}`",
                f"- Number coverage: `{result['expected_number_coverage']:.3f}`",
                f"- Citations: `{result['citation_count']}`",
                f"- Generated answerability: `{result.get('generated_answerability_hit')}` ({result.get('generated_answerability_reason', '')})",
                f"- Generated evidence sufficiency: `{result.get('generated_evidence_sufficiency_hit')}` ({result.get('generated_evidence_sufficiency_reason', '')})",
                f"- Citation support: `{result.get('citation_support_hit')}` ({result.get('citation_support_reason', '')})",
                f"- Wrong refusal: `{result.get('wrong_refusal')}`",
                "",
                f"**Question:** {result['question']}",
                "",
                f"**Expected:** {preview_text(result['expected_answer'], 500)}",
                "",
                f"**Answer:** {preview_text(result['answer'], 700)}",
                "",
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
