# RAG Workstation Migration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make a newly cloned checkout on another Windows workstation ready for vector-store expansion, candidate testing, and RAG code iteration.

**Architecture:** Keep source code, tests, and durable documentation in Git. Keep large/local runtime assets out of Git and transfer them through a separate migration bundle or rebuild them from source PDFs and manifests. The new workstation is validated by rebuilding or opening the baseline vector assets, running focused pytest tests, running local BGE-M3 search, and running Qwen smoke evaluation.

**Tech Stack:** Windows PowerShell, Git, conda environment `electro-rag`, Python 3.11, pytest, Marker, local BGE-M3 on CUDA, SQLite vector stores, Ollama Qwen.

---

## File Structure

- Modify: `.gitignore`
  - Keeps large data, caches, local handoff docs, and evaluation outputs out of Git.
- Modify: `tools/vector_store.py`
  - Contains current reranking behavior, including FAQ/troubleshooting support and product-table rollback.
- Modify: `tools/eval_fulltext_qa.py`
  - Contains evaluation metrics and candidate-window behavior.
- Modify: `tests/test_retrieval_pipeline.py`
  - Verifies retrieval/rerank behavior.
- Modify: `tests/test_eval_answerability.py`
  - Verifies answerability and gold-evidence metrics.
- Create: `docs/releases/2026-07-03-rag-mainline-literature-plus-thermofisher.md`
  - Documents the previous full Thermo Fisher candidate.
- Create: `docs/releases/2026-07-06-rag-mainline-literature-plus-thermofisher-faq.md`
  - Documents the FAQ-only candidate direction.
- Create: `docs/migration-new-workstation.md`
  - Human handoff guide for the new computer.
- Create: `environment-electro-rag.yml`
  - Reproducible conda environment seed for the new computer.
- Create outside Git or keep ignored: `data/migration/test/rag_workstation_migration_manifest_20260706.md`
  - Inventory of data/model assets to copy or rebuild.

---

### Task 1: Commit Current Code and Docs

**Files:**
- Modify: `.gitignore`
- Modify: `tools/vector_store.py`
- Modify: `tools/eval_fulltext_qa.py`
- Modify: `tests/test_retrieval_pipeline.py`
- Modify: `tests/test_eval_answerability.py`
- Add: `docs/releases/2026-07-03-rag-mainline-literature-plus-thermofisher.md`
- Add: `docs/releases/2026-07-06-rag-mainline-literature-plus-thermofisher-faq.md`
- Add: `docs/superpowers/plans/2026-06-25-qwen-generation-layer-tuning.md`
- Add: `docs/superpowers/plans/2026-06-29-rag-fast-answer-path.md`
- Add: `docs/superpowers/plans/2026-07-06-rag-workstation-migration.md`

- [ ] **Step 1: Verify the focused test suite**

Run:

```powershell
conda run -n electro-rag python -m pytest tests/test_retrieval_pipeline.py tests/test_eval_answerability.py
```

Expected:

```text
29 passed
```

- [ ] **Step 2: Review the files to stage**

Run:

```powershell
git status --short
git diff --stat
```

Expected staged candidates include code/tests/docs only. Do not stage `data/`, `.codex_deps/`, `QA.txt`, model caches, vector databases, or generated evaluation outputs.

- [ ] **Step 3: Stage only durable project files**

Run:

```powershell
git add .gitignore tools/vector_store.py tools/eval_fulltext_qa.py tests/test_retrieval_pipeline.py tests/test_eval_answerability.py docs/releases docs/superpowers/plans/2026-06-25-qwen-generation-layer-tuning.md docs/superpowers/plans/2026-06-29-rag-fast-answer-path.md docs/superpowers/plans/2026-07-06-rag-workstation-migration.md
```

- [ ] **Step 4: Commit the migration-ready code state**

Run:

```powershell
git commit -m "chore: prepare rag migration state"
```

- [ ] **Step 5: Push to GitHub**

Run:

```powershell
git push origin master
```

Expected: GitHub repository includes the current code/test/doc state needed by the new workstation.

---

### Task 2: Add Reproducible Environment Notes

**Files:**
- Create: `environment-electro-rag.yml`
- Create: `docs/migration-new-workstation.md`

- [ ] **Step 1: Export the current conda environment**

Run:

```powershell
conda env export -n electro-rag --from-history > environment-electro-rag.yml
```

Expected: `environment-electro-rag.yml` contains the top-level packages explicitly installed into `electro-rag`.

- [ ] **Step 2: Add pip requirements note to the migration guide**

Create `docs/migration-new-workstation.md` with this starting content:

```markdown
# New Workstation Migration Guide

## Git Checkout

```powershell
git clone https://github.com/zzy680566-creator/electro-LLM.git
cd electro-LLM
```

## Conda Environment

```powershell
conda env create -f environment-electro-rag.yml
conda activate electro-rag
conda run -n electro-rag pip install -r requirements-fulltext.txt
conda run -n electro-rag pip install -r requirements-bge-m3.txt
```

## Required Local Runtime

- NVIDIA CUDA-capable GPU for local BGE-M3 embedding builds.
- Ollama installed with the Qwen model used by this project.
- Marker model/cache paths restored or allowed to rebuild locally.
```

- [ ] **Step 3: Verify environment docs are tracked**

Run:

```powershell
git status --short environment-electro-rag.yml docs/migration-new-workstation.md
```

Expected: both files appear as untracked or modified and are ready for review.

---

### Task 3: Inventory Non-Git Data Assets

**Files:**
- Create ignored file: `data/migration/test/rag_workstation_migration_manifest_20260706.md`

- [ ] **Step 1: Create the partition-level test directory**

Run:

```powershell
New-Item -ItemType Directory -Force data\migration\test
```

- [ ] **Step 2: Write the migration manifest**

Create `data/migration/test/rag_workstation_migration_manifest_20260706.md` with these sections:

```markdown
# RAG Workstation Migration Manifest 2026-07-06

## Must Copy or Rebuild

- `QA.txt`
- `data/vector/rag_mainline_literature_frozen_20260630_bge.sqlite3`
- `data/vector/rag_mainline_literature_frozen_20260630_manifest.json`
- Current candidate vector DB selected for expansion.
- Source chunks used by the selected candidate.
- `data/fulltext/download_manifest.csv`
- `data/raw/literature_records.csv`
- `data/processed/approved_dois.txt`
- Newly added PDFs not yet ingested.
- Local BGE-M3 model cache or explicit download instructions.
- Marker model cache or explicit download instructions.

## Optional But Useful

- Historical evaluation reports under `data/eval/test/`.
- Previous candidate vector DBs used for A/B comparison.
- Fulltext assets needed for figure/table citation inspection.
```

- [ ] **Step 3: Record actual file existence**

Run:

```powershell
Get-Item QA.txt, data\vector\rag_mainline_literature_frozen_20260630_bge.sqlite3, data\vector\rag_mainline_literature_frozen_20260630_manifest.json, data\fulltext\download_manifest.csv, data\raw\literature_records.csv, data\processed\approved_dois.txt
```

Expected: PowerShell prints each available file and errors for any missing file. Add missing-file notes to the manifest.

---

### Task 4: Package or Copy the Data Bundle

**Files:**
- Read: `data/migration/test/rag_workstation_migration_manifest_20260706.md`
- Write outside Git or to external storage: migration archive/folder

- [ ] **Step 1: Decide transfer mode**

Use one of:

```text
External drive folder: preferred for large SQLite/PDF/model-cache assets.
Archive file: acceptable for smaller data-only bundles.
Rebuild on new workstation: acceptable if PDFs/manifests and model downloads are reliable.
```

- [ ] **Step 2: Copy minimum expansion assets**

Copy these to the transfer location:

```text
QA.txt
data/vector/rag_mainline_literature_frozen_20260630_bge.sqlite3
data/vector/rag_mainline_literature_frozen_20260630_manifest.json
data/fulltext/download_manifest.csv
data/raw/literature_records.csv
data/processed/approved_dois.txt
data/processed/literature_marker_chunks_repaired_frozen_20260630.jsonl
```

- [ ] **Step 3: Copy candidate-specific assets**

Copy the current candidate DB and source chunks named in the release notes or manifest. For the FAQ-only path, include:

```text
data/vector/test/rag_mainline_literature_plus_thermofisher_faq_20260706_bge.sqlite3
data/vector/test/rag_mainline_literature_plus_thermofisher_faq_20260706_manifest.json
```

If those files are not meant to transfer, record the rebuild command in the manifest instead.

---

### Task 5: Bootstrap the New Workstation

**Files:**
- Read: `docs/migration-new-workstation.md`
- Read: `environment-electro-rag.yml`
- Restore: non-Git data bundle into matching paths

- [ ] **Step 1: Clone the repository**

Run on the new workstation:

```powershell
git clone https://github.com/zzy680566-creator/electro-LLM.git
cd electro-LLM
```

- [ ] **Step 2: Create and update the conda environment**

Run:

```powershell
conda env create -f environment-electro-rag.yml
conda run -n electro-rag pip install -r requirements-fulltext.txt
conda run -n electro-rag pip install -r requirements-bge-m3.txt
```

- [ ] **Step 3: Restore local data assets**

Copy the migration bundle into the repository root so paths remain unchanged, especially:

```text
data/vector/
data/processed/
data/fulltext/
data/raw/
QA.txt
```

- [ ] **Step 4: Configure BGE-M3 for GPU**

Run before BGE commands:

```powershell
$env:LOCAL_BGE_M3_DEVICE="cuda"
$env:LOCAL_BGE_M3_MODEL="data\model_cache\huggingface\models--BAAI--bge-m3\snapshots\5617a9f61b028005a4858fdac845db406aefb181"
$env:LOCAL_BGE_M3_CACHE="data\model_cache\huggingface"
```

Adjust `LOCAL_BGE_M3_MODEL` if the copied cache uses a different path.

---

### Task 6: Verify the New Workstation

**Files:**
- Read: `tests/test_retrieval_pipeline.py`
- Read: `tests/test_eval_answerability.py`
- Read: `tools/vector_store.py`
- Read: `tools/eval_fulltext_qa.py`

- [ ] **Step 1: Run focused code tests**

Run:

```powershell
conda run -n electro-rag python -m pytest tests/test_retrieval_pipeline.py tests/test_eval_answerability.py
```

Expected:

```text
29 passed
```

- [ ] **Step 2: Verify BGE search can open the baseline DB**

Run:

```powershell
$env:LOCAL_BGE_M3_DEVICE="cuda"
conda run --no-capture-output -n electro-rag python tools\vector_store.py search "SDS-PAGE band smiling troubleshooting" --db data\vector\rag_mainline_literature_frozen_20260630_bge.sqlite3 --provider local-bge-m3 --top-k 5
```

Expected: Search returns ranked chunks without CPU-only fallback unless explicitly accepted.

- [ ] **Step 3: Check GPU use during embedding/search**

Run in another PowerShell window while a BGE command is active:

```powershell
nvidia-smi
```

Expected: Python process appears on the GPU. If not, stop the large build and correct `LOCAL_BGE_M3_DEVICE`, model path, or cache path.

- [ ] **Step 4: Run retrieval evaluation smoke**

Run:

```powershell
conda run --no-capture-output -n electro-rag python tools\eval_fulltext_qa.py --qa QA.txt --db data\vector\rag_mainline_literature_frozen_20260630_bge.sqlite3 --provider local-bge-m3 --top-k 5 --candidate-k 60 --out data\eval\test\migration_retrieval_smoke.jsonl --report data\eval\test\migration_retrieval_smoke.md
```

Expected: Evaluation writes both output files under `data/eval/test/`.

---

### Task 7: Expand and Test a New Candidate DB

**Files:**
- Read: `tools/register_local_pdfs.py`
- Read: `tools/fulltext_ingest.py`
- Read: `tools/repair_fulltext_chunks.py`
- Read: `tools/vector_store.py`
- Write ignored outputs under partition-level test or named candidate paths.

- [ ] **Step 1: Register only the new PDF batch**

Run:

```powershell
chcp 65001
$env:PYTHONIOENCODING="utf-8"
$env:PYTHONUTF8="1"
$env:TQDM_DISABLE="1"
$env:DISABLE_TQDM="true"

conda run --no-capture-output -n electro-rag python tools\register_local_pdfs.py `
  --pdf-dir data\fulltext\new_downloads `
  --manifest data\fulltext\download_manifest.csv `
  --approved-dois data\processed\approved_dois.txt `
  --literature-csv data\raw\literature_records.csv `
  --manual-queue data\fulltext\manual_queue.csv `
  --allow-no-doi `
  --batch-id 20260706_new_workstation_batch `
  --move-to data\fulltext\downloads
```

- [ ] **Step 2: Ingest only that batch with Marker**

Run:

```powershell
conda run --no-capture-output -n electro-rag python tools\fulltext_ingest.py `
  --source-mode download-manifest `
  --download-manifest data\fulltext\download_manifest.csv `
  --batch-id 20260706_new_workstation_batch `
  --pdf-converters marker `
  --chunks-out data\processed\test\literature_marker_chunks_20260706_new_workstation_batch.jsonl `
  --assets-dir data\fulltext\test\assets_literature_marker_20260706_new_workstation_batch `
  --model-cache-dir data\model_cache\datalab_models
```

- [ ] **Step 3: Build a candidate vector DB**

Run:

```powershell
$env:LOCAL_BGE_M3_DEVICE="cuda"
conda run --no-capture-output -n electro-rag python tools\vector_store.py build `
  --chunks data\processed\test\literature_marker_chunks_20260706_new_workstation_batch.jsonl `
  --db data\vector\test\rag_candidate_20260706_new_workstation_batch_bge.sqlite3 `
  --provider local-bge-m3 `
  --reset
```

- [ ] **Step 4: Evaluate the candidate**

Run:

```powershell
conda run --no-capture-output -n electro-rag python tools\eval_fulltext_qa.py `
  --qa QA.txt `
  --db data\vector\test\rag_candidate_20260706_new_workstation_batch_bge.sqlite3 `
  --provider local-bge-m3 `
  --top-k 5 `
  --candidate-k 60 `
  --out data\eval\test\rag_candidate_20260706_new_workstation_batch_results.jsonl `
  --report data\eval\test\rag_candidate_20260706_new_workstation_batch_report.md
```

Expected: Candidate report is generated under `data/eval/test/` without writing ad hoc outputs into production directories.

---

## Self-Review

- Spec coverage: The plan covers Git code migration, environment reproduction, data/model asset inventory, new workstation bootstrap, smoke verification, and future candidate expansion/testing.
- Placeholder scan: No task uses TBD/TODO or unbounded "add appropriate" language.
- Type consistency: Commands consistently use the `electro-rag` conda environment and project-local Windows paths.
