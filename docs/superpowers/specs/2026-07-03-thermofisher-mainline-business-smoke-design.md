# Thermo Fisher Mainline Candidate Business Smoke Design

## Objective

Validate `data/vector/rag_mainline_literature_plus_thermofisher_20260703_bge.sqlite3` through the actual query path before promoting it beyond candidate status. The smoke should verify that the candidate can answer realistic business questions across FAQ, Thermo Fisher manuals, western workflow, and existing non-Thermo literature without large regressions.

## Scope

This smoke uses two entry styles:

- CLI query path: run the same retrieval/generation path a user would exercise from the local RAG command line.
- Batch business simulation: run a compact Qwen smoke set through `tools/eval_qwen_rag_generation.py` against the candidate DB.

This design does not replace the frozen mainline DB. It writes new test inputs, result JSONL files, and reports under `data/eval/test/`.

## Candidate Database

- Candidate: `data/vector/rag_mainline_literature_plus_thermofisher_20260703_bge.sqlite3`
- Base: `data/vector/rag_mainline_literature_frozen_20260630_bge.sqlite3`
- Added Thermo Fisher DB: `data/vector/test/thermofisher_unbuilt_plus_faq_cleaned_bge.sqlite3`
- Expected provider/dimensions: `local-bge-m3` / `1024`
- Expected chunk count: `28378`

## Business Question Set

Create `data/eval/test/mainline_plus_thermofisher_business_smoke_qa.jsonl` with 18-24 realistic questions:

- FAQ and troubleshooting: gel tank cleaning, no current, load-change alarm, wavy dye front, low-current native PAGE.
- Manual and product parameters: NuPAGE shelf life, Novex Tricine shelf life, NativePAGE separation range, Mini Gel Tank behavior.
- Western workflow: PVDF versus nitrocellulose, weak signal, high background, transfer conditions.
- Mainline protection: several existing literature-style questions unrelated to Thermo Fisher to check that Thermo content does not overtake unrelated domains.

The QA answers should be concise enough for automatic scoring. Numeric/product parameter answers must include the expected value explicitly.

## CLI Smoke

Run a small subset of 6-8 representative questions through the actual query/generation command path, with the candidate DB passed explicitly. The CLI smoke should capture:

- question
- generated answer
- cited chunk IDs/titles
- whether at least one citation is present
- whether citation source matches the intended domain

Write results to `data/eval/test/mainline_plus_thermofisher_business_cli_smoke_results.jsonl`.

## Batch Qwen Smoke

Run the full business smoke QA file through:

`tools/eval_qwen_rag_generation.py`

Use:

- `--db data/vector/rag_mainline_literature_plus_thermofisher_20260703_bge.sqlite3`
- `--provider local-bge-m3`
- `--model qwen3.5:9b`
- `--retrieval-mode mainline`
- `--answer-mode full`
- `--top-k 5`

Write:

- `data/eval/test/mainline_plus_thermofisher_business_qwen_smoke_results.jsonl`
- `data/eval/test/mainline_plus_thermofisher_business_qwen_smoke_report.md`

## Acceptance Guidance

Small metric drops are acceptable. The candidate should be considered healthy enough to continue if:

- CLI smoke produces non-empty answers with at least one citation for each question.
- Wrong refusals remain zero or near-zero.
- Citation support remains roughly above 90% for the batch smoke.
- FAQ-style questions do not show a large drop compared with the previous candidate validation.
- Numeric/manual parameter questions do not answer with wrong values.
- Mainline protection questions are not broadly hijacked by Thermo Fisher sources.

Use three possible recommendations:

- `promote_candidate`: candidate is suitable as the preferred mainline candidate for further use.
- `keep_candidate_only`: candidate is usable but should not become default yet.
- `revise_retrieval`: reranking, scope routing, cleaning, or question design needs revision before promotion.

## Error Handling

If Ollama cannot start due sandboxed AppData logging, rerun only the Ollama-dependent command with approval. If local BGE tries to use network or an incomplete project cache, force offline local model settings:

- `TRANSFORMERS_OFFLINE=1`
- `HF_HUB_OFFLINE=1`
- `LOCAL_BGE_M3_MODEL=%USERPROFILE%\.cache\huggingface\hub\models--BAAI--bge-m3\snapshots\5617a9f61b028005a4858fdac845db406aefb181`

## Reporting

Generate a final summary report:

`data/eval/test/mainline_plus_thermofisher_business_smoke_summary.md`

The report should include candidate DB metadata, CLI smoke status, batch metrics, low-scoring cases, source-domain observations, and the final recommendation.
