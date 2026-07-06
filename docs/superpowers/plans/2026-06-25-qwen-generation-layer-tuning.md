# Qwen Generation Layer Tuning Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Improve Qwen RAG answer quality by tuning only prompt/context construction so retrieved evidence is turned into complete, cited answers.

**Architecture:** Keep retrieval, rerank, vector DBs, and evaluation logic unchanged. Modify `tools/rag_answer.py` only in the generation-input layer: `build_messages()` for answer instructions and `format_chunk()` for clearer evidence cards. Add focused tests that inspect the generated prompt/context text without calling Ollama.

**Tech Stack:** Python 3.11 in the `electro-rag` conda environment, pytest, local Ollama Qwen runtime for smoke verification.

---

## Current Status 2026-07-06

This plan has been implemented in the current codebase and superseded by later fast-answer-path work.

- `tools/rag_answer.py` now has compact evidence-card formatting and an evidence-faithful generation prompt.
- `tests/test_rag_answer_prompt.py` covers prompt requirements, evidence-card formatting, short evidence, and direct-answer behavior.
- The later `--answer-mode` work in `tools/eval_qwen_rag_generation.py` extends this plan with `short`, `direct`, and `hybrid` answer modes.
- Focused regression tests pass in the current workspace; full Qwen business validation should use the current preferred DB rather than the older 2026-06-24 incremental DB referenced below.

---

## File Structure

- Modify: `tools/rag_answer.py`
  - `build_messages()` should become a clearer evidence-faithful prompt.
  - `format_chunk()` should produce compact evidence cards with stable English labels.
- Create: `tests/test_rag_answer_prompt.py`
  - Unit tests for prompt requirements and evidence-card formatting.
- Read/Verify: `data/eval/rag_mainline_literature_incremental_20260624_qwen35_smoke.md`
  - Confirm smoke metrics after tuning.

---

### Task 1: Add Prompt Contract Tests

**Files:**
- Create: `tests/test_rag_answer_prompt.py`
- Modify: none

- [ ] **Step 1: Write the failing tests**

Create `tests/test_rag_answer_prompt.py` with:

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from rag_answer import RetrievedChunk, build_messages, format_chunk


def sample_chunk(rank=1, chunk_type="table_row_evidence", text="Prateek total protein content was 27.9%."):
    return RetrievedChunk(
        rank=rank,
        score=0.91,
        base_score=0.88,
        vector_score=0.86,
        keyword_score=0.42,
        rerank_reasons=["table_question"],
        chunk_id=f"chunk-{rank}",
        title="Grass pea protein analysis",
        text=text,
        metadata={
            "journal": "Example Journal",
            "year": "2024",
            "doi": "10.example/grasspea",
            "section": "Results",
            "chunk_type": chunk_type,
        },
    )


def test_build_messages_requires_complete_key_facts_and_numbers():
    messages = build_messages("根据表4，Prateek 的总蛋白质含量是多少？", [sample_chunk()], context_chars=500)
    combined = "\n".join(message["content"] for message in messages)

    assert "完整保留关键数字" in combined
    assert "不要省略品种、条件、浓度、时间、单位或比较对象" in combined
    assert "证据里有答案时不要回答无法回答" in combined
    assert "引用必须贴在它支持的事实句末尾" in combined


def test_build_messages_has_table_reading_rules_for_row_and_column_values():
    messages = build_messages("根据表4，Prateek 和 BIO L 212 哪个总蛋白质含量更高？", [sample_chunk()], context_chars=500)
    combined = "\n".join(message["content"] for message in messages)

    assert "表格问题" in combined
    assert "先定位列名" in combined
    assert "再读取同一行对应单元格" in combined
    assert "不要按数字位置猜测" in combined


def test_format_chunk_uses_compact_evidence_card_labels():
    card = format_chunk(sample_chunk(text="BIO L 212 total protein content was 28.7%."), context_chars=500)

    assert "[1]" in card
    assert "title: Grass pea protein analysis" in card
    assert "doi: 10.example/grasspea" in card
    assert "chunk_type: table_row_evidence" in card
    assert "evidence_text: BIO L 212 total protein content was 28.7%." in card
    assert "检索分数" not in card
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```powershell
chcp 65001
$env:PYTHONIOENCODING="utf-8"
$env:PYTHONUTF8="1"
conda run --no-capture-output -n electro-rag python -m pytest tests\test_rag_answer_prompt.py
```

Expected: tests fail because current prompt lacks the exact generation-contract phrases and `format_chunk()` still uses verbose Chinese labels and score text.

---

### Task 2: Tune `format_chunk()` Evidence Cards

**Files:**
- Modify: `tools/rag_answer.py`
- Test: `tests/test_rag_answer_prompt.py`

- [ ] **Step 1: Replace `format_chunk()` output with compact evidence cards**

In `tools/rag_answer.py`, update `format_chunk()` to:

```python
def format_chunk(chunk: RetrievedChunk, context_chars: int) -> str:
    metadata = chunk.metadata
    journal = str(metadata.get("journal", "")).strip()
    year = str(metadata.get("year", "")).strip()
    doi = str(metadata.get("doi", "")).strip()
    url = str(metadata.get("url", "")).strip()
    section = str(metadata.get("section", "")).strip()
    chunk_type = str(metadata.get("chunk_type", "")).strip()
    text = chunk.text[:context_chars].strip()
    source = " ".join(part for part in [journal, year] if part).strip()
    return "\n".join(
        part
        for part in [
            f"[{chunk.rank}]",
            f"title: {chunk.title}",
            f"source: {source}" if source else "",
            f"doi: {doi}" if doi else "",
            f"url: {url}" if url else "",
            f"section: {section}" if section else "",
            f"chunk_type: {chunk_type}" if chunk_type else "",
            f"evidence_text: {text}",
        ]
        if part
    )
```

- [ ] **Step 2: Run prompt tests**

Run:

```powershell
chcp 65001
$env:PYTHONIOENCODING="utf-8"
$env:PYTHONUTF8="1"
conda run --no-capture-output -n electro-rag python -m pytest tests\test_rag_answer_prompt.py
```

Expected: the `format_chunk()` test passes; prompt tests still fail until Task 3.

---

### Task 3: Tune `build_messages()` Generation Instructions

**Files:**
- Modify: `tools/rag_answer.py`
- Test: `tests/test_rag_answer_prompt.py`

- [ ] **Step 1: Update the active `build_messages()`**

In the second, active `build_messages()` definition in `tools/rag_answer.py`, keep natural answers but make the evidence contract explicit. Use this system content structure:

```python
system = (
    "你是电泳实验、方法与仪器问题的专业问答助手。只基于给定检索资料回答，"
    "不要编造资料中没有的具体参数、结论或出处。直接回答用户问题，能一句话回答就一句话回答；"
    "需要解释时再补充简短依据。\n"
    "生成答案必须满足这些规则："
    "1. 完整保留关键数字、单位、样本名、品种名、条件、浓度、时间和比较对象；"
    "不要省略品种、条件、浓度、时间、单位或比较对象。"
    "2. 引用必须贴在它支持的事实句末尾，例如 [1] 或 [1][3]，不要把引用集中堆在段落末尾。"
    "3. 证据里有答案时不要回答无法回答；如果只有部分证据，就先回答已有证据能支持的部分，再说明缺口。"
    "4. 如果资料不足以支持某个结论，明确写出当前检索资料不足以支持该结论，不要硬凑。"
    "5. 常规实验经验只能作为建议，必须标明“基于常规排查经验”，不能伪装成文献结论。"
    "6. 涉及高压、电泳缓冲液、染料、紫外观察或仪器操作时，提醒遵守实验室 SOP 和安全要求。"
    "7. 直接输出最终答案，不要输出思考过程。\n"
    "表格问题规则：先定位列名，再读取同一行对应单元格；不要按数字位置猜测。"
    "如果问题要求比较两个或多个对象，必须分别列出每个对象的值和单位，再给出比较结论。"
    "优先使用 chunk_type 为 table_row_evidence、pdf_table_row_evidence、table_column_evidence 的资料。"
)
```

Use this user content shape:

```python
user = f"""/no_think

用户问题：
{question}

检索资料：
{context}

请用中文自然回答。不要使用固定模板；根据问题需要选择一句话、短段落或少量 bullet。
如果问题只是在问定义、数值、条件、表格内容或文献结论，直接给答案和必要引用即可。
如果问题是在问异常、失败原因或排查方案，再写可能原因和建议步骤。
引用来源只列实际用到的编号，并说明它支持了什么。
"""
```

- [ ] **Step 2: Remove the dead duplicate `build_messages()`**

Delete the earlier inactive `build_messages()` definition that appears before the active one. Keep only one `build_messages()` function in the file so future tuning does not accidentally edit the wrong prompt.

- [ ] **Step 3: Run prompt tests**

Run:

```powershell
chcp 65001
$env:PYTHONIOENCODING="utf-8"
$env:PYTHONUTF8="1"
conda run --no-capture-output -n electro-rag python -m pytest tests\test_rag_answer_prompt.py
```

Expected: all prompt tests pass.

---

### Task 4: Run Focused Regression Tests

**Files:**
- Modify: none
- Test: `tests/test_rag_answer_prompt.py`, `tests/test_eval_qwen_generation_metrics.py`

- [ ] **Step 1: Run prompt and generation-metric tests**

Run:

```powershell
chcp 65001
$env:PYTHONIOENCODING="utf-8"
$env:PYTHONUTF8="1"
conda run --no-capture-output -n electro-rag python -m pytest tests\test_rag_answer_prompt.py tests\test_eval_qwen_generation_metrics.py
```

Expected: all tests pass.

- [ ] **Step 2: Run answerability regression tests**

Run:

```powershell
chcp 65001
$env:PYTHONIOENCODING="utf-8"
$env:PYTHONUTF8="1"
conda run --no-capture-output -n electro-rag python -m pytest tests\test_eval_answerability.py
```

Expected: all tests pass.

---

### Task 5: Run Qwen 5QA Smoke With Real-Time Progress

**Files:**
- Modify: `data/eval/rag_mainline_literature_incremental_20260624_qwen35_smoke.jsonl`
- Modify: `data/eval/rag_mainline_literature_incremental_20260624_qwen35_smoke.md`

- [ ] **Step 1: Run the smoke evaluation**

Run:

```powershell
chcp 65001
$env:PYTHONIOENCODING="utf-8"
$env:PYTHONUTF8="1"
$env:TQDM_DISABLE="1"
$env:DISABLE_TQDM="true"
conda run --no-capture-output -n electro-rag python tools\eval_qwen_rag_generation.py `
  --qa QA.txt `
  --db data\vector\rag_mainline_literature_incremental_20260624_bge.sqlite3 `
  --provider local-bge-m3 `
  --model qwen3.5:9b `
  --top-k 5 `
  --context-chars 1400 `
  --temperature 0.1 `
  --max-tokens 900 `
  --limit 5 `
  --out data\eval\rag_mainline_literature_incremental_20260624_qwen35_smoke.jsonl `
  --report data\eval\rag_mainline_literature_incremental_20260624_qwen35_smoke.md
```

Expected: command prints `[1/5]` through `[5/5]` progress in real time and writes the report.

- [ ] **Step 2: Read the smoke summary**

Run:

```powershell
Get-Content -Path data\eval\rag_mainline_literature_incremental_20260624_qwen35_smoke.md -TotalCount 30
```

Expected target for this first tuning pass:

```text
Generated Answerability >= 60%
Generated Evidence Sufficiency >= 60%
Citation Support Rate >= 80%
Wrong Refusal Rate close to 0%
```

If the target is not met, inspect the low-coverage cases in the same report and repeat Task 3 with one small prompt adjustment.

---

### Task 6: Decide Whether To Run Full 50QA

**Files:**
- Read: `data/eval/rag_mainline_literature_incremental_20260624_qwen35_smoke.md`

- [ ] **Step 1: Apply the decision rule**

Use this rule:

```text
If smoke Generated Answerability >= 60%, Generated Evidence Sufficiency >= 60%, Citation Support Rate >= 80%, and Wrong Refusal Rate <= 20%, run full 50QA.
Otherwise, continue prompt/context tuning on 5QA smoke.
```

- [ ] **Step 2: If targets are met, run 50QA**

Run:

```powershell
chcp 65001
$env:PYTHONIOENCODING="utf-8"
$env:PYTHONUTF8="1"
$env:TQDM_DISABLE="1"
$env:DISABLE_TQDM="true"
conda run --no-capture-output -n electro-rag python tools\eval_qwen_rag_generation.py `
  --qa QA.txt `
  --db data\vector\rag_mainline_literature_incremental_20260624_bge.sqlite3 `
  --provider local-bge-m3 `
  --model qwen3.5:9b `
  --top-k 5 `
  --context-chars 1400 `
  --temperature 0.1 `
  --max-tokens 900 `
  --out data\eval\rag_mainline_literature_incremental_20260624_qwen35_report.jsonl `
  --report data\eval\rag_mainline_literature_incremental_20260624_qwen35_report.md
```

Expected: command prints `[1/50]` through `[50/50]` progress in real time and writes the full report.

---

## Self-Review

- Spec coverage: The plan implements the confirmed prompt + context small joint tuning and leaves retrieval/vector/rerank untouched.
- Placeholder scan: No placeholders remain; all commands and test content are explicit.
- Type consistency: Tests use the existing `RetrievedChunk`, `build_messages()`, and `format_chunk()` APIs.
