# Project Instructions

In this repository, run Python, pytest, pip, and project scripts through the
`electro-rag` conda environment.

Use commands such as:

```powershell
conda run -n electro-rag python ...
conda run -n electro-rag python -m pytest ...
conda run -n electro-rag pip ...
```

Do not use the base Python environment unless the user explicitly asks for it.

Put smoke-test and temporary test artifacts under the nearest top-level
partition's `test` directory, with at most one `test` directory per partition.

For paths under `data/`, the partition is the first directory below `data`.
Examples:

```text
data/fulltext/...   -> data/fulltext/test/
data/raw/...        -> data/raw/test/
data/processed/...  -> data/processed/test/
data/eval/...       -> data/eval/test/
```

For paths outside `data/`, the partition is the first directory below the
repository root. Examples:

```text
tools/... -> tools/test/
docs/...  -> docs/test/
```

Create the partition-level `test` directory before writing test artifacts if it
does not exist. Do not create nested `test` directories under every subfolder
unless the user explicitly asks for a more local test area.

Do not create ad hoc debug, smoke, retry, or probe output directories directly
under production directories such as `data/fulltext/`.

## Fulltext/RAG ingest command conventions

When generating or running literature fulltext ingest commands on Windows, make
the commands stream progress and avoid encoding/progress-bar problems:

- Run `chcp 65001` before long Python ingest commands.
- Set `$env:PYTHONIOENCODING="utf-8"` and `$env:PYTHONUTF8="1"` before running
  Python.
- Use `conda run --no-capture-output -n electro-rag ...` for long-running
  Python commands so Marker/fulltext ingest output appears in real time.
- Set `$env:TQDM_DISABLE="1"` and `$env:DISABLE_TQDM="true"` for Marker,
  embedding, and other long-running ingest commands. Prefer stable plain-text
  progress over tqdm progress bars in this Windows terminal.

## BGE embedding command conventions

When building or querying vector stores with the local BGE-M3 embedder, default
to GPU execution on this Windows workstation:

- Set `$env:LOCAL_BGE_M3_DEVICE="cuda"` before commands using
  `--provider local-bge-m3`.
- Prefer a project-local or explicit local model path/cache when available, for
  example `$env:LOCAL_BGE_M3_MODEL=...` and `$env:LOCAL_BGE_M3_CACHE=...`, to
  avoid HuggingFace cache symlink/download problems.
- For long-running BGE embedding builds, keep the same UTF-8 and no-tqdm
  environment settings listed above.
- After starting a BGE embedding build, check `nvidia-smi` when practical. If the
  Python embedding process is not visible on the GPU, pause and correct the
  device/model-cache settings before letting a large build continue on CPU.
- Use CPU only when the user explicitly asks for CPU execution or GPU execution
  fails and the fallback is reported to the user.

For project Markdown derived from literature PDFs, use Marker as the default PDF
converter. Treat `pymupdf4llm` as a fallback only when Marker fails or when the
user explicitly asks to compare or use the fallback converter. Do not use
`pymupdf4llm` output as the primary basis for production RAG cleaning/chunking
decisions when Marker output is available.

On Windows, run Marker through the project ingest scripts rather than direct
ad hoc converter calls. The project scripts configure Marker for stable local
runs: project-local model/temp paths, disabled tqdm progress bars, and
single-worker PDF text extraction to avoid sandbox/pipe permission errors.

For literature PDF ingestion, default to processing only the newly added PDF
batch rather than all historical downloaded PDFs. Register new PDFs with a
specific `--batch-id`, then pass that same `--batch-id` to
`tools/fulltext_ingest.py`. Only run all downloaded PDFs when the user
explicitly asks for a full rebuild.

Example pattern:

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
  --batch-id YYYYMMDD_new_downloads `
  --move-to data\fulltext\downloads

conda run --no-capture-output -n electro-rag python tools\fulltext_ingest.py `
  --source-mode download-manifest `
  --download-manifest data\fulltext\download_manifest.csv `
  --batch-id YYYYMMDD_new_downloads `
  --pdf-converters marker `
  --chunks-out data\processed\literature_marker_chunks_YYYYMMDD_new_downloads.jsonl `
  --assets-dir data\fulltext\assets_literature_marker_YYYYMMDD_new_downloads `
  --model-cache-dir data\model_cache\datalab_models
```
