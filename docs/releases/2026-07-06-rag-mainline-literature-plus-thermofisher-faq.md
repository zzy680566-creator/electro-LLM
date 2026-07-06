# RAG Mainline Literature + Thermo Fisher FAQ Candidate

Date: 2026-07-06

## Summary

Built a new candidate vector database that keeps the frozen mainline literature baseline and adds only the cleaned Thermo Fisher FAQ/troubleshooting increment.

- Candidate DB: `data/vector/test/rag_mainline_literature_plus_thermofisher_faq_20260706_bge.sqlite3`
- Manifest: `data/vector/test/rag_mainline_literature_plus_thermofisher_faq_20260706_manifest.json`
- Base DB: `data/vector/rag_mainline_literature_frozen_20260630_bge.sqlite3`
- Added DB: `data/vector/test/thermofisher_faq_increment_20260706_bge.sqlite3`
- Final chunks: 27,169

## Filtering Policy

Kept FAQ/troubleshooting records:

- `thermofisher_docsupport_electrophoresis_faq_llm_generic_safe_dedup`: 150 chunks
- `thermofisher_cn_na_electrophoresis_blotting_troubleshooting`: 25 chunks

Excluded manual, brochure, workflow, landing, and product-spec records:

- `thermofisher_protein_gel_electrophoresis_techniques_handbook`: 603 chunks
- `thermofisher_precast_protein_gels_brochure_pdf`: 108 chunks
- `thermofisher_western_blotting_handbook_zh`: 451 chunks
- `thermofisher_western_workflow_overview_brochure_zh`: 44 chunks
- `thermofisher_protein_gel_electrophoresis_landing`: 3 chunks

The goal is to preserve useful cross-vendor electrophoresis FAQ support while removing Thermo/Invitrogen/NuPAGE/Novex product specification bias from the default mainline extension.

## Validation

- FAQ retrieval: Answerability Top5 150/150; evidence sufficiency Top5 150/150; token Top5 150/150.
- Business retrieval: Answerability Top5 19/22; evidence sufficiency Top5 19/22.
- Mainline protection subset: token Top5 7/7.
- Manual/product smoke: Answerability Top5 3/24; evidence sufficiency Top5 3/24.

The manual/product smoke drop is expected because product-spec manuals and brochures were intentionally excluded from the default candidate.

## Known Shortcomings

- The candidate no longer supports Thermo product specification questions by default, including NuPAGE/Novex gel percentages, shelf life, and separation range.
- Business smoke is slightly lower than the full Thermo Fisher candidate measured earlier, which had 20/22 answerability Top5.
- BGE runs emitted non-fatal HuggingFace cache permission warnings.

## Rollback

- Literature-only rollback: `data/vector/rag_mainline_literature_frozen_20260630_bge.sqlite3`
- Full Thermo candidate rollback/reference: `data/vector/rag_mainline_literature_plus_thermofisher_20260703_bge.sqlite3`

This candidate is not promoted as the default DB yet. It remains under `data/vector/test` for A/B review.
