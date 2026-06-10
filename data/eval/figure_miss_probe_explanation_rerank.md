# Full-text QA Retrieval Evaluation

- Vector DB: `data\vector\rag_mainline_literature_candidate_bge.sqlite3`
- QA file: `data\eval\figure_miss_probe_questions.jsonl`
- Results: `data\eval\figure_miss_probe_explanation_rerank.jsonl`
- Questions: 3
- Top-k: 5
- Candidate-k: 60
- Scope routing: `on`
- Scope doc-k: 6
- Score: `0.7 * vector + 0.3 * keyword + type_boost`
- Rerank: `query-aware second stage for figure/table/number/method evidence`
- Type boosts: `table:0.04,figure_context:0.04,methods:0.02,results:0.02,abstract:0.01,abbreviations:-0.04`

## Summary

| Metric | Result |
|---|---:|
| Quote Top1 | 1/3 = 33.3% |
| Quote Top3 | 2/3 = 66.7% |
| Quote Top5 | 2/3 = 66.7% |
| Normalized Quote Top1 | 3/3 = 100.0% |
| Normalized Quote Top3 | 3/3 = 100.0% |
| Normalized Quote Top5 | 3/3 = 100.0% |
| Token Top1 | 2/3 = 66.7% |
| Token Top3 | 3/3 = 100.0% |
| Token Top5 | 3/3 = 100.0% |
| Answerability Top5 | 3/3 = 100.0% |

## By Type

| Type | Questions | Token Top3 | Token Top5 |
|---|---:|---:|---:|
| 图释关联题 | 3 | 3/3 = 100.0% | 3/3 = 100.0% |

## By Route

| Route | Questions |
|---|---:|
| `hard_document:hard` | 1 |
| `medium_anchor_first:medium` | 2 |
