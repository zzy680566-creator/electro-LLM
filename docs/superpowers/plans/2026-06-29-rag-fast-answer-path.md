# RAG Fast Answer Path Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reduce QA latency by adding a short-evidence generation path and narrow direct-answer fast paths for simple table/fact questions.

**Architecture:** Keep retrieval and reranking unchanged. Add helpers in `tools/rag_answer.py` that extract 3-6 high-value evidence sentences, can build a short-context prompt, and can directly answer safe table/fact questions without calling Ollama. Add an opt-in `--answer-mode` to `tools/eval_qwen_rag_generation.py` so baseline behavior remains unchanged.

**Tech Stack:** Python 3.11 in the `electro-rag` conda environment, pytest, existing SQLite/BGE/Ollama pipeline.

---

## Current Status 2026-07-06

This plan has been implemented in the current codebase.

- `tools/rag_answer.py` contains `EvidenceExcerpt`, `select_short_evidence()`, `format_short_evidence_context()`, `build_short_evidence_messages()`, and `try_direct_answer()`.
- `tools/eval_qwen_rag_generation.py` exposes `--answer-mode` with `full`, `short`, `direct`, and the later `hybrid` mode.
- Focused regression coverage lives in `tests/test_rag_answer_prompt.py`, `tests/test_eval_qwen_generation_metrics.py`, and `tests/test_eval_answerability.py`.
- Historical red/green output from the initial tests-first pass is not reconstructed here; use this note as the current implementation status.

---

## File Structure

- Modify: `tools/rag_answer.py`
  - Add `EvidenceExcerpt` and short-evidence helpers.
  - Add `try_direct_answer()` for narrow table and fact cases.
  - Add `build_short_evidence_messages()` for LLM calls with compressed context.
- Modify: `tools/eval_qwen_rag_generation.py`
  - Add `--answer-mode {full,short,direct}`.
  - Skip Ollama when `direct` mode can answer from evidence.
- Modify: `tests/test_rag_answer_prompt.py`
  - Add focused tests for short-evidence extraction and direct-answer behavior.

---

### Task 1: Tests First

- [ ] Add tests that require short evidence to include ranks, numbers, and units.
- [ ] Add tests that require table questions to direct-answer two row values and a comparison.
- [ ] Add tests that require simple fact questions to direct-answer a tracking dye and concentration.
- [ ] Run the focused tests and verify they fail before production changes.

### Task 2: Implement Helpers

- [ ] Add `EvidenceExcerpt` and `select_short_evidence()` in `tools/rag_answer.py`.
- [ ] Add `format_short_evidence_context()` and `build_short_evidence_messages()`.
- [ ] Add `try_direct_answer()` with conservative table/fact gates.
- [ ] Preserve existing `build_messages()` behavior for full mode.

### Task 3: Wire Evaluation Mode

- [ ] Add `--answer-mode` to `tools/eval_qwen_rag_generation.py`.
- [ ] In `direct` mode, use direct answer if available; otherwise call Ollama with short evidence.
- [ ] In `short` mode, always call Ollama with short evidence.
- [ ] In `full` mode, keep existing behavior.

### Task 4: Verify

- [ ] Run prompt/helper tests.
- [ ] Run Qwen metric tests and answerability tests.
- [ ] Provide smoke-test commands for `--answer-mode short` and `--answer-mode direct`.
