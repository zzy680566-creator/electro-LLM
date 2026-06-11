# Answerability Metrics Repair Design

## Goal

Repair the full-text QA retrieval evaluation so it reports two distinct notions of answerability:

- A strict metric that checks whether the retrieved evidence directly covers the expected answer.
- A broader evidence-sufficiency metric that checks whether Top5 likely contains enough evidence to answer the question, including cross-language cases where the expected answer is Chinese and the evidence is English.

## Context

Task 7 exposed a mismatch in the current metric. Retrieval improved to `Token Top5 = 46/50`, `Normalized Quote Top5 = 46/50`, table questions stayed `14/14`, and figure questions improved to `14/15`. However, `Answerability Top5` was only `33/50`.

Manual inspection found many false negatives:

- Gold quote exact or normalized hits were present, but `answerability_top5_hit` was false.
- Some evidence was present in the full chunk but not in the `text_preview` used by the metric.
- Chinese expected answers and English evidence had little token overlap despite being semantically aligned.

## Metric Semantics

### Strict Answerability Top5

`answerability_top5_hit` remains a conservative metric. It answers:

> Does Top5 directly cover the expected answer's key answer elements?

It should improve over the current implementation by evaluating full retrieved text rather than only previews and by normalizing scientific units and number formats. It may still fail cross-language paraphrases when there is not enough shared scientific terminology, and that is acceptable because the metric is intentionally strict.

### Evidence Sufficiency Top5

Add `evidence_sufficiency_top5_hit` and `evidence_sufficiency_reason`. This metric answers:

> Does Top5 contain enough reliable evidence that the question is likely answerable?

It is broader than strict answerability. It may pass when any of these strong evidence signals are present:

- Exact quote hit in Top5.
- Normalized quote hit in Top5.
- Token Top5 hit with no number conflict.
- High normalized quote overlap with no number conflict.
- For context-bound questions, the evidence also matches the route constraints, such as DOI, figure/table reference, or same anchored document evidence.

The metric should not pass when there is obvious evidence conflict, especially numeric conflict or wrong context for figure/table questions.

## Data Flow

`evaluate_one()` already computes per-rank quote, normalized quote, and token hit flags. It should pass those signals, along with full retrieved text, into the answerability helpers.

Top details should include a full evaluation text field used for metrics but should keep `text_preview` for reporting readability. Reports should summarize both strict and broad metrics.

## Reporting

The summary table should include:

- `Answerability Top5`
- `Evidence Sufficiency Top5`

Miss diagnostics should show:

- `Answerability Top5 hit: ...`
- `Evidence Sufficiency Top5 hit: ...`

This allows a failed strict metric and a passed sufficiency metric to be interpreted correctly.

## Tests

Tests should cover these cases:

- Exact gold quote hit makes evidence sufficiency pass even when Chinese expected answer token overlap is low.
- Full chunk text, not preview text, is used for strict answerability.
- Chinese expected answer with English scientific evidence can pass evidence sufficiency through normalized quote or exact quote signals.
- Wrong context or wrong figure/table evidence does not pass sufficiency for context-bound questions.
- Numeric conflict prevents sufficiency even when some text overlaps.

## Non-Goals

- Do not add an LLM judge.
- Do not translate expected answers or evidence.
- Do not change retrieval or reranking behavior in this repair.
- Do not remove existing quote, normalized quote, or token metrics.
