# Answerability Metrics Repair Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Split strict answerability from broad evidence sufficiency so retrieval reports do not undercount cross-language answerable evidence.

**Architecture:** Keep `answerability_top5_hit` as the strict metric, but evaluate it against full retrieved text instead of preview text. Add `evidence_sufficiency_top5_hit` and `evidence_sufficiency_reason` as a broader metric that can pass from exact quote, normalized quote, token hit, or high normalized overlap when numbers and context do not conflict.

**Tech Stack:** Python standard library, existing full-text QA evaluator, pytest.

---

## File Structure

- Modify `tools/eval_fulltext_qa.py`
  - Owns evaluation result schema, per-question evaluation, answerability helpers, evidence sufficiency helper, and report output.
- Modify `tests/test_eval_answerability.py`
  - Adds regression tests for full-text strict answerability and evidence sufficiency behavior.
- Modify `docs/superpowers/plans/2026-06-10-figure-caption-rerank.md`
  - Update Task 7 status after rerunning full evaluation.

---

### Task 1: Add Evidence Sufficiency Tests

**Files:**
- Modify: `tests/test_eval_answerability.py`

- [x] **Step 1: Add failing tests**

Append these tests:

```python
from eval_fulltext_qa import evidence_sufficiency_hit


def test_evidence_sufficiency_accepts_exact_quote_for_cross_language_answer():
    expected = "使用的天然琼脂糖凝胶的浓度为 1%，每个加样孔中加载了 4 微克的蛋白质。"
    top_details = [
        {
            "text_preview": "Section: A. BSA, IgG, and lysozyme",
            "text_for_eval": "1% agarose native gel electrophoresis of BSA, IgG, LYZ. Four μg of each protein were loaded per well.",
            "exact_quote_hit": True,
            "normalized_quote_hit": True,
            "normalized_quote_overlap": 1.0,
            "token_hit": True,
        }
    ]

    hit, reason = evidence_sufficiency_hit(expected, top_details, context_bound=True)

    assert hit is True
    assert reason == "exact_quote_hit"


def test_evidence_sufficiency_rejects_numeric_conflict():
    expected = "每个加样孔中加载了 4 微克的蛋白质。"
    top_details = [
        {
            "text_preview": "Forty μg of each protein were loaded per well.",
            "text_for_eval": "Forty μg of each protein were loaded per well.",
            "exact_quote_hit": False,
            "normalized_quote_hit": False,
            "normalized_quote_overlap": 0.95,
            "token_hit": True,
        }
    ]

    hit, reason = evidence_sufficiency_hit(expected, top_details, context_bound=True)

    assert hit is False
    assert reason == "number_conflict"
```

- [x] **Step 2: Run tests and confirm failure**

Run:

```powershell
C:\conda\envs\electro-rag\python.exe -m pytest tests\test_eval_answerability.py -q
```

Expected: FAIL with `ImportError: cannot import name 'evidence_sufficiency_hit'`.

---

### Task 2: Evaluate Strict Answerability With Full Text

**Files:**
- Modify: `tools/eval_fulltext_qa.py`
- Modify: `tests/test_eval_answerability.py`

- [x] **Step 1: Add failing full-text test**

Append this test:

```python
def test_answerability_hit_uses_text_for_eval_when_preview_is_truncated():
    expected = "The toxic amino acid is ODAP and consuming 300-400 g/day for 2-4 months can cause paralysis of lower limbs."
    top_details = [
        {
            "text_preview": "Grass pea is a grain legume crop.",
            "text_for_eval": (
                "Grass pea contains a toxic non-protein amino acid called ODAP. "
                "It can lead to neuro-lathyrism causing paralysis of lower limbs if consumed "
                "in high quantity (300-400 g/day) for continuous 2-4 months."
            ),
        }
    ]

    hit, reason = answerability_hit(expected, top_details, context_bound=False)

    assert hit is True
    assert reason == "expected_answer_token_coverage"
```

- [x] **Step 2: Run test and confirm failure**

Run:

```powershell
C:\conda\envs\electro-rag\python.exe -m pytest tests\test_eval_answerability.py::test_answerability_hit_uses_text_for_eval_when_preview_is_truncated -q
```

Expected: FAIL because `answerability_hit()` only reads `text_preview`.

- [x] **Step 3: Update strict answerability text selection**

In `answerability_hit()`, replace combined text construction with:

```python
combined_text = " ".join(
    str(detail.get("text_for_eval") or detail.get("text_preview", ""))
    for detail in top_details
)
```

- [x] **Step 4: Run answerability tests**

Run:

```powershell
C:\conda\envs\electro-rag\python.exe -m pytest tests\test_eval_answerability.py -q
```

Expected: all answerability tests pass except tests waiting for evidence sufficiency implementation.

---

### Task 3: Add Evidence Sufficiency Metric

**Files:**
- Modify: `tools/eval_fulltext_qa.py`
- Modify: `tests/test_eval_answerability.py`

- [x] **Step 1: Add EvalResult fields**

Add to `EvalResult`:

```python
    evidence_sufficiency_top5_hit: bool
    evidence_sufficiency_reason: str
```

- [x] **Step 2: Add helper functions**

Add after `answerability_hit()`:

```python
def evidence_sufficiency_hit(expected_answer: str, top_details: list[dict], context_bound: bool) -> tuple[bool, str]:
    combined_text = " ".join(
        str(detail.get("text_for_eval") or detail.get("text_preview", ""))
        for detail in top_details
    )
    number_score = answerability_number_score(expected_answer, combined_text)
    if re.search(r"\d", expected_answer) and number_score < 0.75:
        return False, "number_conflict"

    if any(bool(detail.get("exact_quote_hit")) for detail in top_details):
        return True, "exact_quote_hit"
    if any(bool(detail.get("normalized_quote_hit")) for detail in top_details):
        return True, "normalized_quote_hit"
    if any(bool(detail.get("token_hit")) for detail in top_details):
        return True, "token_hit"
    if any(float(detail.get("normalized_quote_overlap") or 0.0) >= (0.88 if context_bound else 0.82) for detail in top_details):
        return True, "high_normalized_quote_overlap"

    strict_hit, strict_reason = answerability_hit(expected_answer, top_details, context_bound)
    if strict_hit:
        return True, strict_reason
    return False, "insufficient_evidence"
```

- [x] **Step 3: Add per-rank detail fields**

In `evaluate_one()`, add `token_hit` and `text_for_eval` to each `top_details` item:

```python
            "token_hit": token_hits[rank - 1],
            "text_for_eval": pair[5]["text"],
```

- [x] **Step 4: Compute and store sufficiency**

After `answerability_hit(...)`, compute:

```python
    sufficiency_hit, sufficiency_reason = evidence_sufficiency_hit(
        str(item.get("answer", "")).strip(),
        top_details,
        context_bound,
    )
```

Pass into `EvalResult`:

```python
        evidence_sufficiency_top5_hit=sufficiency_hit,
        evidence_sufficiency_reason=sufficiency_reason,
```

- [x] **Step 5: Update report and CLI summary**

In `write_report()`, add:

```python
        ("Evidence Sufficiency Top5", "evidence_sufficiency_top5_hit"),
```

In miss diagnostics, add:

```python
            lines.append(
                f"- Evidence Sufficiency Top5 hit: `{result.evidence_sufficiency_top5_hit}` ({result.evidence_sufficiency_reason})"
            )
```

In CLI summary metrics, add:

```python
        ("evidence_sufficiency_top5", "evidence_sufficiency_top5_hit"),
```

- [x] **Step 6: Run answerability tests**

Run:

```powershell
C:\conda\envs\electro-rag\python.exe -m pytest tests\test_eval_answerability.py -q
```

Expected: PASS.

---

### Task 4: Verify Full Evaluation Metrics

**Files:**
- Output: `data/eval/rag_mainline_literature_candidate_retrieval_scoped_results.jsonl`
- Output: `data/eval/rag_mainline_literature_candidate_retrieval_scoped_report.md`
- Modify: `docs/superpowers/plans/2026-06-10-figure-caption-rerank.md`

- [x] **Step 1: Run unit tests**

Run:

```powershell
C:\conda\envs\electro-rag\python.exe -m pytest tests\test_figure_rerank.py tests\test_eval_answerability.py -q
```

Expected: PASS.

- [x] **Step 2: Run full scoped eval**

Run:

```powershell
C:\conda\envs\electro-rag\python.exe tools\eval_fulltext_qa.py `
  --qa QA.txt `
  --db data\vector\rag_mainline_literature_candidate_bge.sqlite3 `
  --provider local-bge-m3 `
  --top-k 5 `
  --candidate-k 60 `
  --out data\eval\rag_mainline_literature_candidate_retrieval_scoped_results.jsonl `
  --report data\eval\rag_mainline_literature_candidate_retrieval_scoped_report.md
```

Expected:

```text
Token Top5 >= 45/50
Normalized Quote Top5 >= 44/50
Evidence Sufficiency Top5 >= 46/50
Table questions remain 14/14 Token Top5
Figure questions Token Top5 >= 13/15
```

- [x] **Step 3: Update Task 7 status**

In `docs/superpowers/plans/2026-06-10-figure-caption-rerank.md`, update the Task 7 status note with the new Evidence Sufficiency result. Mark Task 7 Step 4 complete only if the expected thresholds pass.

- [x] **Step 4: Run final status check**

Run:

```powershell
git status --short
```

Expected: only intended source, test, plan/spec, and eval output changes are visible.
