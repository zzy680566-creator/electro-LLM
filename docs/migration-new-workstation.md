# New Workstation Migration Guide

## Git Checkout

```powershell
git clone https://github.com/zzy680566-creator/electro-LLM.git
cd electro-LLM
```

## Conda Environment

Create the base project environment, then install the project-specific Python dependencies:

```powershell
conda env create -f environment-electro-rag.yml
conda activate electro-rag
conda run -n electro-rag pip install -r requirements-fulltext.txt
conda run -n electro-rag pip install -r requirements-bge-m3.txt
```

Use the `electro-rag` environment for project commands:

```powershell
conda run -n electro-rag python -m pytest
conda run -n electro-rag python tools\vector_store.py --help
```

## Required Local Runtime

- NVIDIA CUDA-capable GPU for local BGE-M3 embedding builds.
- Ollama installed with the Qwen model used by this project.
- Marker model/cache paths restored or allowed to rebuild locally.
- Local BGE-M3 model cache restored or allowed to download.

## Restore Non-Git Assets

Git contains code, tests, and durable documentation. Restore or rebuild these local assets separately:

- `QA.txt`
- `data/vector/rag_mainline_literature_frozen_20260630_bge.sqlite3`
- `data/vector/rag_mainline_literature_frozen_20260630_manifest.json`
- Current candidate vector DB selected for expansion.
- Source chunks used by the selected candidate.
- `data/fulltext/download_manifest.csv`
- `data/raw/literature_records.csv`
- `data/processed/approved_dois.txt`
- Newly added PDFs not yet ingested.
- Local BGE-M3 and Marker model caches, if avoiding fresh downloads.

## BGE-M3 GPU Defaults

Set these before BGE build/search/evaluation commands, adjusting paths to match the restored cache:

```powershell
$env:LOCAL_BGE_M3_DEVICE="cuda"
$env:LOCAL_BGE_M3_MODEL="data\model_cache\huggingface\models--BAAI--bge-m3\snapshots\5617a9f61b028005a4858fdac845db406aefb181"
$env:LOCAL_BGE_M3_CACHE="data\model_cache\huggingface"
```

For long-running ingest or embedding commands on Windows:

```powershell
chcp 65001
$env:PYTHONIOENCODING="utf-8"
$env:PYTHONUTF8="1"
$env:TQDM_DISABLE="1"
$env:DISABLE_TQDM="true"
```

Use `conda run --no-capture-output -n electro-rag ...` for long-running commands so progress is visible.

## Smoke Verification

Run focused code tests first:

```powershell
conda run -n electro-rag python -m pytest tests/test_retrieval_pipeline.py tests/test_eval_answerability.py
```

Then verify that BGE search can open the restored baseline DB:

```powershell
$env:LOCAL_BGE_M3_DEVICE="cuda"
conda run --no-capture-output -n electro-rag python tools\vector_store.py search "SDS-PAGE band smiling troubleshooting" --db data\vector\rag_mainline_literature_frozen_20260630_bge.sqlite3 --provider local-bge-m3 --top-k 5
```

Run `nvidia-smi` while BGE commands are active. If the Python process is not visible on the GPU, stop large builds and fix the device/model-cache settings before continuing.
