# RAG Mainline Literature + Thermo Fisher Release 2026-07-03

## Summary

This release formalizes `data/vector/rag_mainline_literature_plus_thermofisher_20260703_bge.sqlite3` as the current preferred query baseline without renaming or rebuilding the DB.

It combines the 2026-06-30 literature-only frozen vector baseline with a Thermo Fisher handbook, brochure, landing-page, and FAQ layer. The DB contains 28,378 chunks, uses `local-bge-m3`, and has 1024-dimensional embeddings.

## Contents

Base layer:

- `data/vector/rag_mainline_literature_frozen_20260630_bge.sqlite3`
- 26,994 literature chunks
- Role: rollback literature-only baseline

Added Thermo Fisher layer:

- `data/vector/test/thermofisher_unbuilt_plus_faq_cleaned_bge.sqlite3`
- Source chunks: `data/processed/test/thermofisher_unbuilt_plus_faq_cleaned_chunks_merged.jsonl`
- 1,384 added chunks
- 0 chunk-id overlaps during merge

Thermo Fisher records:

| Record | Chunks |
|---|---:|
| `thermofisher_protein_gel_electrophoresis_techniques_handbook` | 603 |
| `thermofisher_western_blotting_handbook_zh` | 451 |
| `thermofisher_docsupport_electrophoresis_faq_llm_generic_safe_dedup` | 150 |
| `thermofisher_precast_protein_gels_brochure_pdf` | 108 |
| `thermofisher_western_workflow_overview_brochure_zh` | 44 |
| `thermofisher_cn_na_electrophoresis_blotting_troubleshooting` | 25 |
| `thermofisher_protein_gel_electrophoresis_landing` | 3 |

## Validation

Primary reports:

- `data/eval/test/mainline_plus_thermofisher_business_smoke_summary.md`
- `data/eval/test/mainline_plus_thermofisher_business_cli_smoke_report.md`
- `data/eval/test/mainline_plus_thermofisher_business_qwen_smoke_report.md`
- `data/eval/test/rag_mainline_plus_thermofisher_validation_summary.md`
- `data/eval/test/rag_mainline_plus_thermofisher_faq_qwen150_full_report.md`
- `data/eval/test/rag_mainline_plus_thermofisher_manual_smoke_retrieval_report.md`
- `data/eval/test/rag_mainline_plus_thermofisher_manual_concise_qwen12_full_report.md`

Observed validation summary:

- Business smoke recommendation: `promote_candidate`
- CLI smoke: 8/8 answers present, 8/8 answers with citations, 7/8 domain hits
- Batch Qwen business smoke: 22/22 answers with citations, 14/22 generated answerability, 14/22 evidence sufficiency, 20/22 citation support
- FAQ Qwen 150 candidate: 135/150 generated answerability, 145/150 citation support
- Manual retrieval smoke: 4/24 Top5 answerability
- Manual Qwen 12: 7/12 generated answerability

## Known Shortcomings

- Manual retrieval is still the weakest part of this baseline. The next quality pass should target Thermo/manual chunk metadata, routing, and reranking rather than the literature layer.
- Many literature-layer chunks inherit empty `domain`, `source_type`, and `parser` metadata from the frozen literature baseline.
- The added Thermo Fisher DB and source chunks are stored under `test` paths. This release note and the manifest record them as provenance for the formalized baseline.
- Vendor handbook and FAQ content should not be presented as universal literature conclusions. Literature conclusions should not be presented as instrument operating procedures.

## Rollback

Use the literature-only frozen baseline if Thermo Fisher layering causes domain hijacking or citation regressions:

```text
data/vector/rag_mainline_literature_frozen_20260630_bge.sqlite3
```

Its manifest is:

```text
data/vector/rag_mainline_literature_frozen_20260630_manifest.json
```

## Manifest

Machine-readable release metadata:

```text
data/vector/rag_mainline_literature_plus_thermofisher_20260703_manifest.json
```

Future improvements should create a new dated candidate or frozen release id instead of overwriting this DB in place.
