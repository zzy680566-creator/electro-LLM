# Rerank Audit

This document audits the current retrieval scoring and reranking rules. It is meant to make each rule inspectable before adding more QA-driven tweaks.

## Scoring Layers

### First-stage score

Implemented in `tools/vector_store.py`.

```text
base_score = 0.7 * vector_score + 0.3 * keyword_score + chunk_type_adjustment
```

`chunk_type_adjustment()` applies static chunk-type priors before query-aware reranking.

| Chunk type | Adjustment | Rationale | Test coverage |
|---|---:|---|---|
| `table` | `+0.04` | Tables are dense evidence for tabular questions. | Indirect: `tests/test_figure_rerank.py`, full 50QA eval |
| `pdf_table_full_evidence` | `+0.05` | Structured full-table evidence. | Indirect: full 50QA eval |
| `pdf_table_row_evidence` | `+0.04` | Structured table row evidence. | Indirect: full 50QA eval |
| `pdf_table_extreme_evidence` | `+0.055` | Precomputed max/min evidence is useful for extrema questions. | Indirect: full 50QA eval |
| `table_row_evidence` | `+0.015` | Markdown-derived row evidence. | Indirect: full 50QA eval |
| `table_column_evidence` | `+0.04` | Column evidence supports column-oriented queries. | Indirect: full 50QA eval |
| `figure_context` | `+0.04` | Figure-near text often carries caption/evidence. | `tests/test_figure_rerank.py` indirectly |
| `figure_evidence` | `+0.015` | Derived figure evidence. | `tests/test_figure_rerank.py` indirectly |
| `figure_bundle_evidence` | `+0.015` | Bundled caption plus nearby mentions. | `tests/test_figure_rerank.py` indirectly |
| `methods` | `+0.02` | Method sections are high-value for protocol/condition questions. | `tests/test_method_condition_rerank.py` indirectly |
| `method_evidence` | `+0.005` | Derived method evidence. Kept small to avoid overpromoting synthetic chunks. | `tests/test_method_condition_rerank.py` |
| `results` | `+0.02` | Results sections often answer phenomenon/comparison questions. | Indirect |
| `abstract` | `+0.01` | Abstract can contain concise global answers. | Indirect |
| `front_matter` | `-0.18` | Usually metadata/noisy text. | No direct unit test |
| `abbreviations` | `-0.08` | Usually low-value acronym lists. | `tests/test_repair_fulltext_chunks.py` covers one misclassification repair path |

### Second-stage rerank

Implemented in `second_stage_rerank_score()` in `tools/vector_store.py`.

Final reranked score:

```text
reranked = base_score + bonus + 0.03 * keyword_score + 0.01 * vector_score
```

The small extra keyword/vector terms keep first-stage relevance in the final tie-break.

Figure and method bonuses are clipped before the final score is computed:

```text
MAX_FIGURE_BONUS = 0.20
MAX_METHOD_BONUS = 0.20
```

## Second-stage Reason Tags

### General penalties and overlaps

| Reason | Trigger | Score delta | Standard | Test coverage |
|---|---|---:|---|---|
| `visual_only_penalty` | `is_visual_only_chunk(text, metadata)` | `-0.12` | Penalize image-only chunks with too little text. | No direct unit test |
| `number_match` | Query and chunk share extracted numbers. | `+min(0.06, 0.015 * shared_number_count)` | Numeric overlap is useful, but capped to avoid number spam. | Indirect: `tests/test_eval_answerability.py`, full 50QA |
| `key_term_match` | Query and chunk share key terms. | `+min(0.05, 0.01 * shared_term_count)` | Lexical anchor after vector retrieval. | Indirect: most rerank tests |
| `low_value_type_penalty` | `front_matter` or `abbreviations`, unless metadata question. | `-0.08` | Suppress low-value metadata-like chunks. | Indirect: pH repair test prevents a valid pH chunk staying `abbreviations` |

### Figure rerank

Applies only when `query_profile(query)["figure_question"]` is true.

| Reason | Trigger | Score delta | Standard | Test coverage |
|---|---|---:|---|---|
| `figure_type` | Chunk type is `figure_context`, `figure_evidence`, or `figure_bundle_evidence`. | `+0.05` | Prefer figure-shaped evidence for figure questions. | `tests/test_figure_rerank.py` indirectly |
| `figure_evidence` | Chunk type is `figure_evidence`. | `+0.015` | Small extra boost for derived figure evidence. | Indirect |
| `figure_bundle_ref_match` | Figure bundle metadata ref matches query figure ref. | `+0.10` | Exact figure reference should matter strongly. | `test_figure_entity_match_score_rewards_panel_specific_proteins` indirectly |
| `figure_bundle_ref_mismatch` | Figure bundle has a ref but it does not match query figure ref. | `-0.06` | Avoid wrong-figure captions. | No direct negative unit test |
| `figure_bundle_evidence` | Query has no explicit figure ref and chunk is figure bundle. | `+0.03` | Generic figure questions can use bundled evidence. | Indirect |
| `figure_ref_match` | Query figure ref appears in chunk text. | `+0.10` | Exact figure mention is a strong anchor. | `tests/test_figure_rerank.py` indirectly |
| `figure_caption` | Chunk text looks like a figure caption. | `+0.04` | Captions are often answer-bearing. | Indirect |
| `figure_explanation_context` | Figure explanation question, chunk is body/method/results, has entity terms plus explanation terms. | `+0.20`, subject to `MAX_FIGURE_BONUS` | For "why/explain/result" figure questions, same-entity prose can help, but cannot override vector relevance alone. | `test_figure_explanation_question_rewards_same_entity_results_text` |
| `figure_detail_completion_context` | Figure detail question, chunk has required entities, detail/load terms, and matching numbers. | `+0.20`, subject to `MAX_FIGURE_BONUS` | For figure detail questions, body/method chunks can complete caption evidence, but the total figure bonus is clipped. | `test_figure_detail_question_rewards_same_doi_method_text`, `test_figure_detail_completion_requires_core_protein_entities`, `test_figure_rerank_respects_semantic_mismatch` |

### Figure entity scoring

Implemented in `figure_entity_match_score()` and included in figure rerank.

| Reason | Trigger | Score delta | Standard | Test coverage |
|---|---|---:|---|---|
| `figure_entity_ref` | Metadata/text figure ref matches query ref. | `+0.06` | Figure identity match. | `tests/test_figure_rerank.py` indirectly |
| `figure_entity_ref_mismatch` | Query has figure ref but chunk does not match. | `-0.04` | Penalize wrong figure entity evidence. | `test_figure_entity_match_score_rewards_specific_lane_caption` compares against bad text |
| `figure_entity_terms` | Query entities overlap chunk tokens. | `+min(0.12, 0.03 + 0.12 * coverage)` | Reward lane/sample/buffer/protein entity completeness. | `test_figure_entity_match_score_rewards_specific_lane_caption`, `test_figure_entity_match_score_rewards_panel_specific_proteins` |
| `figure_lane_numbers` | Query lane numbers appear in chunk. | `+min(0.08, 0.02 + 0.08 * coverage)` | Lane-number completeness. | `test_figure_entity_match_score_rewards_specific_lane_caption` |
| `figure_number_units` | Query numbers/units appear in chunk. | `+min(0.06, 0.02 * hit_count)` | Numeric/unit completeness for figure details. | `test_figure_entity_match_score_rewards_panel_specific_proteins` |
| `figure_caption_text` | Text includes `caption/fig/figure` plus a number. | `+0.02` | Small caption-form prior. | Indirect |

### Table rerank

Applies only when `query_profile(query)["table_question"]` is true.

| Reason | Trigger | Score delta | Standard | Test coverage |
|---|---|---:|---|---|
| `table_type` | Chunk type is `table` or `pdf_table_full_evidence`. | `+0.08` | Prefer table-shaped evidence for table questions. | Indirect: full 50QA table metrics |
| `table_row_evidence` | Chunk type is row/column evidence. | `+0.035`, plus `-0.03` if no query key terms in text. | Row evidence should stay grounded to query terms. | Indirect |
| `table_column_evidence` | Chunk type is `table_column_evidence`. | `+0.06` | Column evidence can answer column lookup questions. | Indirect |
| `table_extreme_evidence` | Chunk type is `pdf_table_extreme_evidence`. | `+0.11` | Precomputed extrema evidence for max/min questions. | Indirect |
| `table_extreme_query` | Query asks max/min/highest/lowest. | `+0.08` | Extra boost only for extrema-shaped queries. | Indirect |
| `structured_pdf_table` | Chunk type starts with `pdf_table_`. | `+0.06` | Prefer structured PDF table extraction over noisy markdown. | Indirect |
| `table_ref_match` | Query table ref appears in chunk. | `+0.08` | Exact table reference. | Indirect |
| `tabular_text` | Text has tabular markdown shape. | `+0.04` | Table-like text prior. | Indirect |
| `table_row_term_match` | Query terms match row text. | `+0.08` | Row-level lexical grounding. | Indirect |

### Method and condition rerank

Applies when `query_profile(query)["method_question"]` is true.

| Reason | Trigger | Score delta | Standard | Test coverage |
|---|---|---:|---|---|
| `method_context` | Chunk type is `methods`, `method_evidence`, `body`, or `results`. | `+0.025` | Method questions often need method/results/body context. | `tests/test_method_condition_rerank.py` indirectly |
| `method_evidence` | Chunk type is `method_evidence`. | `+0.015`; subtract `0.015` when query has numbers but chunk does not. | Prefer derived method evidence, but do not overpromote numberless method chunks. | `tests/test_method_condition_rerank.py` |
| `method_parameter_units` | Method question explicitly asks relevant gel roles and chunk has unit-bearing parameters. | `+min(0.08, 0.02 * unique_unit_count)` | Reward complete experimental conditions. | `test_method_parameter_match_score_rewards_complete_sds_page_conditions` |
| `method_parameter_roles` | Query has explicit role terms and chunk has at least three gel role terms. | `+0.08` | Stacking/resolving/slab/height context completeness. | `test_method_parameter_match_score_rewards_complete_sds_page_conditions` |
| `method_parameter_dimension_set` | Role context plus at least two distinct `mm`/`cm` measurements. | `+0.08`, subject to `MAX_METHOD_BONUS` | General thickness/length dimension completeness, not tied to one SDS-PAGE setup. | `test_second_stage_rerank_prefers_complete_sds_page_parameter_chunk` |
| `method_parameter_gel_percent_set` | Role context plus at least two distinct percentage values. | `+0.06`, subject to `MAX_METHOD_BONUS` | General stacking/resolving or gradient concentration evidence. | `test_method_parameter_match_score_rewards_complete_sds_page_conditions` indirectly |
| `method_parameter_ph_pair` | Query asks for buffer/pH comparison and chunk contains at least two pH values. | `+0.12`, subject to `MAX_METHOD_BONUS` | General pH pair completeness for buffer comparison, not tied to Tris-only values. | `test_method_parameter_match_score_rewards_ph_comparison_pair`, `test_second_stage_rerank_prefers_complete_tris_ph_chunk` |
| `method_parameter_interpretation` | Same pH comparison query and chunk mentions `protein modifications`/`less gel-induced`. | `+0.04` | Prefer pH evidence that includes the interpretation. | `test_method_parameter_match_score_rewards_ph_comparison_pair` indirectly |

Boundary tests:

- `test_method_parameter_match_score_does_not_reward_unrelated_units`
- `test_method_parameter_match_score_does_not_reward_gel_dimensions_for_detergent_temperature_question`

These are important overfitting guards.

## Evaluation Scope Routing

Implemented only in `tools/eval_fulltext_qa.py`. This affects evaluation retrieval reports, not necessarily normal CLI search unless the same routing is reused.

### Route selection

| Route | Trigger | Strength | Notes |
|---|---|---|---|
| `hard_document` | Query contains explicit DOI. | `hard` | Filters to target DOI if possible. |
| `medium_anchor_first` | Figure/table question with context-bound words, or other context-bound text. | `medium` | Selects candidate DOI anchors but currently does not filter; adds soft DOI/type/ref bonuses. |
| `soft_domain_boost` | Method/condition question without context-bound route. | `soft` | Adds preferred-type soft bonus. |
| `open_global` | Generic question. | `none` | No scope preference. |

### Scope rerank reasons

| Reason | Trigger | Score delta | Standard | Test coverage |
|---|---|---:|---|---|
| `scope_doi_candidate` | Hard scope and row DOI is a candidate DOI. | `+0.03` | Prefer explicit DOI target. | No direct unit test |
| `scope_doi_candidate_soft` | Medium scope and row DOI is among candidate DOIs. | `+0.012` | Soft document anchoring. | Full 50QA route diagnostics |
| `scope_preferred_type` | Chunk type is in route preferred evidence types. | `+0.015` | Route-aware evidence type preference. | Indirect |
| `scope_figure_ref` | Route has target figure and row text/metadata matches it. | `+0.08` | Figure ref grounding in eval. | Indirect |
| `scope_table_ref` | Route has target table and row text matches it. | `+0.07` | Table ref grounding in eval. | Indirect |
| `soft_scope_type` | Soft route and chunk type is preferred. | `+0.01` | Small domain preference. | Indirect |

### Document anchor selection

Used by `select_candidate_dois()` for medium scope.

| Component | Score delta | Standard |
|---|---:|---|
| Shared route terms | `+min(0.14, 0.018 * shared_term_count)` | Document-level lexical anchoring. |
| Earlier first-stage rank | `+max(0, 0.035 * (1 - rank / 1200))` | Earlier retrieved documents are more likely anchors. |
| Repeated DOI hits | `+min(0.02, 0.002 * hit_count)` | Multiple hits strengthen a candidate DOI. |
| Matching figure ref | `+0.18` | Strong figure anchor. |
| Figure-shaped chunk for figure route | `+0.04` | Type consistency. |
| Matching table ref | `+0.16` | Strong table anchor. |
| Table-shaped chunk for table route | `+0.04` | Type consistency. |
| Preferred evidence type | `+0.025` | Evidence type consistency. |

## Current Test Coverage Summary

| Test file | Main coverage |
|---|---|
| `tests/test_figure_rerank.py` | Figure entity extraction, figure entity scoring, figure detail/explanation rerank boundaries. |
| `tests/test_method_condition_rerank.py` | Method parameter scoring, Tris pH pair scoring, SDS-PAGE parameter rerank, negative guards for unrelated units and detergent-temperature query. |
| `tests/test_eval_answerability.py` | Answerability and evidence sufficiency metrics, including `number_missing` vs `number_conflict`. |
| `tests/test_repair_fulltext_chunks.py` | Repair-stage generation of pH comparison method evidence and reclassification of miscategorized abbreviation chunks. |

## Coverage Gaps

- Static `chunk_type_adjustment()` has no direct unit test table.
- Table rerank has no focused synthetic unit tests.
- Eval scope routing has no focused unit tests for route selection, DOI anchoring, or scope bonuses.
- Negative tests are still sparse. The most valuable additions would be:
  - table query that must not overpromote unrelated structured tables;
  - figure ref mismatch penalty test;
  - method question that mentions generic electrophoresis/buffer but should not trigger gel-dimension scoring;
  - scope routing ablation tests on a small fixture.

## Overfitting Risk Notes

The rerank layer is useful because vector-only retrieval misses structured evidence, but it is now rule-heavy. The highest-risk rules are those with large bonuses:

- `figure_explanation_context`: `+0.20`, clipped by `MAX_FIGURE_BONUS`
- `figure_detail_completion_context`: `+0.20`, clipped by `MAX_FIGURE_BONUS`
- document anchor figure/table ref bonuses: `+0.18` / `+0.16`
- `method_parameter_ph_pair`: `+0.12`
- `table_extreme_evidence`: `+0.11`

These rules should remain pattern-based, not QA-answer-specific. Any new rule should ship with:

1. A positive synthetic test.
2. A negative synthetic test proving it does not fire on a nearby unrelated query.
3. Full 50QA eval before/after.
4. A holdout or new QA fixture before treating the improvement as real.
