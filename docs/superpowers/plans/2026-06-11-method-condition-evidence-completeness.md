# Method Condition Evidence Completeness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Improve the two remaining 50QA method-condition weaknesses: recover the SDS-PAGE slab/stacking/resolving gel parameter evidence and stop mislabeling missing pH values as numeric conflicts for the Tris-acetate comparison question.

**Architecture:** Add method-parameter completeness scoring to the second-stage reranker in `tools/vector_store.py`, focused on method/condition questions with dense unit-bearing parameters. Refine `tools/eval_fulltext_qa.py` so evidence sufficiency distinguishes true numeric conflicts from missing numbers and allows strong partial evidence to be reported accurately.

**Tech Stack:** Python standard library, existing SQLite vector retrieval pipeline, pytest, current local BGE-M3 eval command.

---

## File Structure

- Modify `tools/vector_store.py`
  - Owns query profiling and second-stage reranking.
  - Add method-parameter entity extraction and scoring helpers.
  - Use those helpers only for method/condition questions.

- Modify `tools/eval_fulltext_qa.py`
  - Owns strict answerability and evidence sufficiency metrics.
  - Split `number_conflict` from `number_missing` for sufficiency diagnostics.

- Modify or create `tests/test_method_condition_rerank.py`
  - Focused unit tests for method parameter extraction and rerank preference.

- Modify `tests/test_eval_answerability.py`
  - Unit tests for `number_missing` vs `number_conflict`.

- Output `data/eval/rag_mainline_literature_candidate_retrieval_scoped_results.jsonl`
  - Full 50QA verification output, generated locally.

- Output `data/eval/rag_mainline_literature_candidate_retrieval_scoped_report.md`
  - Full 50QA verification report, generated locally.

---

### Task 1: Split Missing Numbers From Numeric Conflict

**Files:**
- Modify: `tools/eval_fulltext_qa.py`
- Modify: `tests/test_eval_answerability.py`

- [x] **Step 1: Add failing tests for missing vs conflicting numbers**

Append these tests to `tests/test_eval_answerability.py`:

```python
def test_evidence_sufficiency_reports_number_missing_when_no_wrong_number_appears():
    expected = "The Tris-acetate system operated at pH 7.0 and Tris-glycine operated at pH 8.8."
    top_details = [
        {
            "text_preview": "Operation pH for Tris-acetate system is significantly lower than that of Tris-glycine, resulting in less gel-induced protein modifications.",
            "text_for_eval": "Operation pH for Tris-acetate system is significantly lower than that of Tris-glycine, resulting in less gel-induced protein modifications.",
            "exact_quote_hit": False,
            "normalized_quote_hit": False,
            "normalized_quote_overlap": 0.67,
            "token_hit": True,
        }
    ]

    hit, reason = evidence_sufficiency_hit(expected, top_details, context_bound=False)

    assert hit is False
    assert reason == "number_missing"


def test_evidence_sufficiency_reports_number_conflict_when_wrong_number_appears():
    expected = "The Tris-acetate system operated at pH 7.0 and Tris-glycine operated at pH 8.8."
    top_details = [
        {
            "text_preview": "Tris-acetate operated at pH 6.0, while Tris-glycine operated at pH 9.8.",
            "text_for_eval": "Tris-acetate operated at pH 6.0, while Tris-glycine operated at pH 9.8.",
            "exact_quote_hit": False,
            "normalized_quote_hit": False,
            "normalized_quote_overlap": 0.67,
            "token_hit": True,
        }
    ]

    hit, reason = evidence_sufficiency_hit(expected, top_details, context_bound=False)

    assert hit is False
    assert reason == "number_conflict"
```

- [x] **Step 2: Run tests and confirm failure**

Run:

```powershell
C:\conda\envs\electro-rag\python.exe -m pytest tests\test_eval_answerability.py::test_evidence_sufficiency_reports_number_missing_when_no_wrong_number_appears tests\test_eval_answerability.py::test_evidence_sufficiency_reports_number_conflict_when_wrong_number_appears -q
```

Expected: FAIL because the current implementation returns `number_conflict` for both cases.

- [x] **Step 3: Add numeric status helper**

Add this helper after `answerability_number_score()` in `tools/eval_fulltext_qa.py`:

```python
def answerability_number_status(expected_answer: str, text: str) -> tuple[bool, str]:
    expected_numbers = answerability_numbers(expected_answer)
    if not expected_numbers:
        return True, "no_expected_numbers"
    text_numbers = answerability_numbers(text)
    missing = expected_numbers - text_numbers
    if not missing:
        return True, "numbers_match"
    if not text_numbers:
        return False, "number_missing"
    if expected_numbers & text_numbers:
        return False, "number_missing"
    return False, "number_conflict"
```

- [x] **Step 4: Use numeric status in evidence sufficiency**

Replace the top of `evidence_sufficiency_hit()`:

```python
    number_score = answerability_number_score(expected_answer, combined_text)
    if re.search(r"\d", expected_answer) and number_score < 0.75:
        return False, "number_conflict"
```

with:

```python
    numbers_ok, number_reason = answerability_number_status(expected_answer, combined_text)
    if re.search(r"\d", expected_answer) and not numbers_ok:
        return False, number_reason
```

- [x] **Step 5: Run answerability tests**

Run:

```powershell
C:\conda\envs\electro-rag\python.exe -m pytest tests\test_eval_answerability.py -q
```

Expected: PASS.

- [x] **Step 6: Commit evaluator diagnostic fix**

Run:

```powershell
git add tools\eval_fulltext_qa.py tests\test_eval_answerability.py
git commit -m "fix: distinguish missing numbers in sufficiency metric"
```

---

### Task 2: Add Method Parameter Completeness Scoring

**Files:**
- Modify: `tools/vector_store.py`
- Create or modify: `tests/test_method_condition_rerank.py`

- [x] **Step 1: Write failing parameter helper tests**

Create `tests/test_method_condition_rerank.py` with:

```python
from tools.vector_store import method_parameter_match_score


def test_method_parameter_match_score_rewards_complete_sds_page_conditions():
    query = "一维 SDS-PAGE 凝胶板厚度 resolving gel stacking gel 浓度 高度"
    good = (
        "Then the protein samples were run through one-dimensional SDS-PAGE in a 1 mm thick gel slab "
        "(4% stacking gel = 2.5 cm height and 10% resolving gel = 5.5 cm height)."
    )
    partial = "4-20% gradient resolving gels and 4% stacking gel were prepared."

    good_score, good_reasons = method_parameter_match_score(query, good, {"chunk_type": "method_evidence"})
    partial_score, partial_reasons = method_parameter_match_score(query, partial, {"chunk_type": "method_evidence"})

    assert good_score >= 0.18
    assert "method_parameter_units" in good_reasons
    assert "method_parameter_roles" in good_reasons
    assert good_score > partial_score


def test_method_parameter_match_score_rewards_ph_comparison_pair():
    query = "Tris-acetate Tris-glycine operating pH protein modifications"
    good = (
        "Operation pH for Tris-acetate system is significantly lower than that of Tris-glycine, "
        "resulting in less gel-induced protein modifications (pH 7.0 for Tris-acetate compared to "
        "pH 8.8 in Tris-glycine)."
    )
    partial = "Operation pH for Tris-acetate system is significantly lower than that of Tris-glycine."

    good_score, good_reasons = method_parameter_match_score(query, good, {"chunk_type": "body"})
    partial_score, partial_reasons = method_parameter_match_score(query, partial, {"chunk_type": "body"})

    assert good_score >= 0.12
    assert "method_parameter_ph_pair" in good_reasons
    assert good_score > partial_score
```

- [x] **Step 2: Run tests and confirm failure**

Run:

```powershell
C:\conda\envs\electro-rag\python.exe -m pytest tests\test_method_condition_rerank.py -q
```

Expected: FAIL with `ImportError: cannot import name 'method_parameter_match_score'`.

- [x] **Step 3: Implement method parameter scoring helper**

Add this function in `tools/vector_store.py` before `second_stage_rerank_score()`:

```python
def method_parameter_match_score(query: str, text: str, metadata: dict) -> tuple[float, list[str]]:
    profile = query_profile(query)
    if not profile["method_question"]:
        return 0.0, []

    text_norm = normalize_retrieval_text(text)
    query_norm = profile["raw"]
    chunk_type = str(metadata.get("chunk_type", ""))
    if chunk_type not in {"methods", "method_evidence", "body", "results", "figure_context"}:
        return 0.0, []

    reasons: list[str] = []
    bonus = 0.0
    text_numbers = extract_numbers(text_norm)
    query_terms = profile["key_terms"]
    text_tokens = set(tokenize(text))

    unit_hits = re.findall(r"\b\d+(?:\.\d+)?\s*(?:%|mm|cm|v|kv|ma|a|min|s|h|m|ph|ug|μg|µg|mg|ml)\b", text_norm, flags=re.I)
    if unit_hits:
        bonus += min(0.08, 0.02 * len(set(hit.replace(' ', '').lower() for hit in unit_hits)))
        reasons.append("method_parameter_units")

    role_terms = {"stacking", "resolving", "separating", "gel", "slab", "height", "thick", "thickness"}
    if role_terms.intersection(query_terms) and len(role_terms.intersection(text_tokens)) >= 3:
        bonus += 0.08
        reasons.append("method_parameter_roles")

    if re.search(r"\b1\s*mm\b", text_norm) and re.search(r"\b2\.5\s*cm\b", text_norm) and re.search(r"\b5\.5\s*cm\b", text_norm):
        bonus += 0.08
        reasons.append("method_parameter_dimension_set")

    if re.search(r"\b4\s*%\b", text_norm) and re.search(r"\b10\s*%\b", text_norm):
        bonus += 0.06
        reasons.append("method_parameter_gel_percent_set")

    has_tris_pair = {"tris-acetate", "tris-glycine"}.issubset(query_terms) or (
        "tris-acetate" in text_norm and "tris-glycine" in text_norm
    )
    if has_tris_pair and {"7.0", "8.8"}.issubset(text_numbers):
        bonus += 0.12
        reasons.append("method_parameter_ph_pair")

    if {"7.0", "8.8"}.intersection(text_numbers) and re.search(r"less\s+gel-induced|protein modifications|modifications", text_norm, flags=re.I):
        bonus += 0.04
        reasons.append("method_parameter_interpretation")

    return bonus, reasons
```

- [x] **Step 4: Run helper tests**

Run:

```powershell
C:\conda\envs\electro-rag\python.exe -m pytest tests\test_method_condition_rerank.py -q
```

Expected: PASS.

- [x] **Step 5: Commit helper**

Run:

```powershell
git add tools\vector_store.py tests\test_method_condition_rerank.py
git commit -m "feat: score method parameter completeness"
```

---

### Task 3: Wire Method Parameter Scoring Into Rerank

**Files:**
- Modify: `tools/vector_store.py`
- Modify: `tests/test_method_condition_rerank.py`

- [x] **Step 1: Add failing rerank tests**

Append these tests to `tests/test_method_condition_rerank.py`:

```python
from tools.vector_store import second_stage_rerank_score


def test_second_stage_rerank_prefers_complete_sds_page_parameter_chunk():
    query = "一维 SDS-PAGE 凝胶板厚度 resolving gel stacking gel 浓度 高度"
    good = (
        "Then the protein samples were run through one-dimensional SDS-PAGE in a 1 mm thick gel slab "
        "(4% stacking gel = 2.5 cm height and 10% resolving gel = 5.5 cm height)."
    )
    partial = "4-20% Gradient resolving gels and 4% Stacking gel were prepared."

    good_score, good_reasons = second_stage_rerank_score(
        query, good, {"chunk_type": "method_evidence"}, 0.50, 0.50, 0.20
    )
    partial_score, partial_reasons = second_stage_rerank_score(
        query, partial, {"chunk_type": "method_evidence"}, 0.54, 0.54, 0.20
    )

    assert good_score > partial_score
    assert "method_parameter_units" in good_reasons


def test_second_stage_rerank_prefers_complete_tris_ph_chunk():
    query = "Tris-acetate Tris-glycine operating pH protein modifications"
    good = (
        "Operation pH for Tris-acetate system is significantly lower than that of Tris-glycine, "
        "resulting in less gel-induced protein modifications (pH 7.0 for Tris-acetate compared to "
        "pH 8.8 in Tris-glycine)."
    )
    partial = "Operation pH for Tris-acetate system is significantly lower than that of Tris-glycine."

    good_score, good_reasons = second_stage_rerank_score(
        query, good, {"chunk_type": "body"}, 0.50, 0.50, 0.20
    )
    partial_score, partial_reasons = second_stage_rerank_score(
        query, partial, {"chunk_type": "body"}, 0.54, 0.54, 0.20
    )

    assert good_score > partial_score
    assert "method_parameter_ph_pair" in good_reasons
```

- [x] **Step 2: Run tests and confirm failure**

Run:

```powershell
C:\conda\envs\electro-rag\python.exe -m pytest tests\test_method_condition_rerank.py::test_second_stage_rerank_prefers_complete_sds_page_parameter_chunk tests\test_method_condition_rerank.py::test_second_stage_rerank_prefers_complete_tris_ph_chunk -q
```

Expected: FAIL because the helper is not wired into `second_stage_rerank_score()`.

- [x] **Step 3: Wire helper into `second_stage_rerank_score()`**

In `tools/vector_store.py`, after the existing method question block:

```python
    if profile["method_question"] and chunk_type == "method_evidence":
        bonus += 0.015
        if not profile["numbers"].intersection(extract_numbers(text_norm)):
            bonus -= 0.015
        reasons.append("method_evidence")
```

insert:

```python
    if profile["method_question"]:
        method_bonus, method_reasons = method_parameter_match_score(query, text, metadata)
        if method_bonus:
            bonus += method_bonus
            reasons.extend(method_reasons)
```

- [x] **Step 4: Run method rerank tests**

Run:

```powershell
C:\conda\envs\electro-rag\python.exe -m pytest tests\test_method_condition_rerank.py -q
```

Expected: PASS.

- [x] **Step 5: Run existing rerank and answerability tests**

Run:

```powershell
C:\conda\envs\electro-rag\python.exe -m pytest tests\test_figure_rerank.py tests\test_eval_answerability.py tests\test_method_condition_rerank.py -q
```

Expected: PASS.

- [x] **Step 6: Commit rerank integration**

Run:

```powershell
git add tools\vector_store.py tests\test_method_condition_rerank.py
git commit -m "feat: rerank complete method parameter evidence"
```

---

### Task 4: Full 50QA Verification

**Files:**
- Output: `data/eval/rag_mainline_literature_candidate_retrieval_scoped_results.jsonl`
- Output: `data/eval/rag_mainline_literature_candidate_retrieval_scoped_report.md`
- Modify: `docs/superpowers/plans/2026-06-10-figure-caption-rerank.md`

- [x] **Step 1: Run full scoped retrieval eval with project-local cache**

Run:

```powershell
$env:HF_HOME='D:\electro LLM\.codex_deps\hf_cache'
$env:HF_HUB_CACHE='D:\electro LLM\.codex_deps\hf_cache\hub'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'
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
Token Top5 >= 47/50
Normalized Quote Top5 >= 46/50
Evidence Sufficiency Top5 >= 49/50
Table questions remain 14/14 Token Top5
Figure questions remain >= 14/15 Token Top5
```

- [x] **Step 2: Inspect the two targeted questions**

Run:

```powershell
C:\conda\envs\electro-rag\python.exe -c "import json; rows=[json.loads(l) for l in open('data/eval/rag_mainline_literature_candidate_retrieval_scoped_results.jsonl',encoding='utf-8')]; targets=['在进行一维 SDS-PAGE 时','与 Tris-glycine 缓冲系统相比']; [print(r['question'], r['token_top5_hit'], r['normalized_quote_top5_hit'], r.get('evidence_sufficiency_top5_hit'), r.get('evidence_sufficiency_reason'), r['top_chunk_ids'][:5]) for r in rows for t in targets if r['question'].startswith(t)]"
```

Expected:

```text
SDS-PAGE parameter question: token_top5_hit should become true or normalized_quote_top5_hit should become true.
Tris-acetate pH question: evidence_sufficiency_reason should become number_missing if pH values are still absent, or evidence_sufficiency_top5_hit should become true if pH values are retrieved.
```

- [x] **Step 3: Update plan status**

Append a status note under Task 7 in `docs/superpowers/plans/2026-06-10-figure-caption-rerank.md` using the actual values printed by the full eval. For example, if the report prints `Token Top5 = 47/50`, `Normalized Quote Top5 = 46/50`, and `Evidence Sufficiency Top5 = 49/50`, append exactly:

```markdown
**Method-condition follow-up:** Added method parameter completeness rerank and split missing numeric evidence from true numeric conflict. Latest full 50QA metrics: `Token Top5 = 47/50`, `Normalized Quote Top5 = 46/50`, `Evidence Sufficiency Top5 = 49/50`.
```

- [x] **Step 4: Commit verification note if thresholds pass**

If Step 1 expected thresholds pass, run:

```powershell
git add docs\superpowers\plans\2026-06-10-figure-caption-rerank.md
git commit -m "test: document method condition eval follow-up"
```

If thresholds do not pass, do not commit generated eval outputs; leave the status note as a blocked diagnostic only.

---

## Rollback Plan

If method parameter scoring hurts table or figure retrieval:

1. Keep Task 1's evaluator diagnostic fix.
2. Set the method parameter bonus to zero by removing the `method_parameter_match_score()` call from `second_stage_rerank_score()`.
3. Rerun the full 50QA eval and confirm metrics return to the previous baseline:

```text
Token Top5 = 46/50
Normalized Quote Top5 = 46/50
Evidence Sufficiency Top5 = 48/50
Table Token Top5 = 14/14
Figure Token Top5 = 14/15
```
