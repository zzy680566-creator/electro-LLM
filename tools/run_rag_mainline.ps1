param(
  [switch]$RunFullQwen,
  [int]$QwenSmokeLimit = 5,
  [string]$QwenModel = "qwen3.5:9b",
  [string]$PythonExe = "",
  [int]$SmokePdfCount = 0,
  [switch]$DisableScopeRouting,
  [int]$ScopeDocK = 6
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$DefaultModelCache = Join-Path $RepoRoot "data\model_cache\datalab_models"
if (-not $env:MODEL_CACHE_DIR) {
  $env:MODEL_CACHE_DIR = $DefaultModelCache
}
$DefaultHfCache = Join-Path $RepoRoot "data\model_cache\huggingface"
if (-not $env:HF_HOME) {
  $env:HF_HOME = $DefaultHfCache
}
if (-not $env:HF_HUB_CACHE) {
  $env:HF_HUB_CACHE = Join-Path $DefaultHfCache "hub"
}
if (-not $env:SENTENCE_TRANSFORMERS_HOME) {
  $env:SENTENCE_TRANSFORMERS_HOME = Join-Path $DefaultHfCache "sentence_transformers"
}
if (-not $env:LOCAL_BGE_M3_CACHE) {
  $env:LOCAL_BGE_M3_CACHE = Join-Path $DefaultHfCache "sentence_transformers"
}
if (-not $env:LOCAL_BGE_M3_MODEL) {
  $BgeSnapshotRoot = Join-Path $env:USERPROFILE ".cache\huggingface\hub\models--BAAI--bge-m3\snapshots"
  if (Test-Path $BgeSnapshotRoot) {
    $LocalBgeSnapshot = Get-ChildItem $BgeSnapshotRoot -Directory |
      Where-Object { Test-Path (Join-Path $_.FullName "modules.json") } |
      Select-Object -First 1
    if ($LocalBgeSnapshot) {
      $env:LOCAL_BGE_M3_MODEL = $LocalBgeSnapshot.FullName
      if (-not $env:HF_HUB_OFFLINE) {
        $env:HF_HUB_OFFLINE = "1"
      }
      if (-not $env:TRANSFORMERS_OFFLINE) {
        $env:TRANSFORMERS_OFFLINE = "1"
      }
    }
  }
}
if (-not $env:PYTHONIOENCODING) {
  $env:PYTHONIOENCODING = "utf-8"
}
if (-not $env:PYTHONUTF8) {
  $env:PYTHONUTF8 = "1"
}
if (-not $env:PARALLEL_DOWNLOAD_WORKERS) {
  $env:PARALLEL_DOWNLOAD_WORKERS = "1"
}
if (-not $env:LOKY_MAX_CPU_COUNT) {
  $env:LOKY_MAX_CPU_COUNT = [string][Environment]::ProcessorCount
}
if (-not $env:DISABLE_TQDM) {
  $env:DISABLE_TQDM = "true"
}
if (-not $env:TQDM_DISABLE) {
  $env:TQDM_DISABLE = "1"
}
New-Item -ItemType Directory -Force $env:MODEL_CACHE_DIR | Out-Null
New-Item -ItemType Directory -Force $env:HF_HOME | Out-Null
New-Item -ItemType Directory -Force $env:HF_HUB_CACHE | Out-Null
New-Item -ItemType Directory -Force $env:SENTENCE_TRANSFORMERS_HOME | Out-Null

if (-not $PythonExe) {
  if ($env:CONDA_PREFIX -and (Test-Path (Join-Path $env:CONDA_PREFIX "python.exe"))) {
    $PythonExe = Join-Path $env:CONDA_PREFIX "python.exe"
  } else {
    $PythonExe = (Get-Command python -ErrorAction Stop).Source
  }
}

$BaselineDb = "data\vector\rag_mainline_literature_frozen_20260630_bge.sqlite3"
$PreferredQueryDb = "data\vector\rag_mainline_literature_plus_thermofisher_20260703_bge.sqlite3"

$PdfDir = "data\fulltext\downloads"
$Manifest = "data\fulltext\download_manifest.csv"
$ApprovedDois = "data\processed\approved_dois.txt"
$LiteratureCsv = "data\raw\literature_records.csv"
$ManualQueue = "data\fulltext\manual_queue.csv"

$LiteratureChunksRaw = "data\processed\literature_marker_chunks.jsonl"
$LiteratureChunksRepaired = "data\processed\literature_marker_chunks_repaired.jsonl"
$LiteratureAssets = "data\fulltext\assets_literature_marker"
$LiteratureTables = "data\fulltext\tables_literature_marker"

$CandidateDb = "data\vector\rag_mainline_literature_candidate_bge.sqlite3"
$OfficialDb = "data\vector\rag_mainline_literature_bge.sqlite3"

$QaFile = "QA.txt"
$RetrievalResults = "data\eval\rag_mainline_literature_candidate_retrieval_results.jsonl"
$RetrievalReport = "data\eval\rag_mainline_literature_candidate_retrieval_report.md"
$SmokeResults = "data\eval\rag_mainline_literature_candidate_qwen35_smoke.jsonl"
$SmokeReport = "data\eval\rag_mainline_literature_candidate_qwen35_smoke.md"
$FullQwenResults = "data\eval\rag_mainline_literature_candidate_qwen35_results.jsonl"
$FullQwenReport = "data\eval\rag_mainline_literature_candidate_qwen35_report.md"

if ($SmokePdfCount -gt 0) {
  $SmokeTag = "smoke_${SmokePdfCount}pdf"
  $LiteratureChunksRaw = "data\processed\literature_marker_chunks_$SmokeTag.jsonl"
  $LiteratureChunksRepaired = "data\processed\literature_marker_chunks_repaired_$SmokeTag.jsonl"
  $LiteratureAssets = "data\fulltext\assets_literature_marker_$SmokeTag"
  $LiteratureTables = "data\fulltext\tables_literature_marker_$SmokeTag"
  $CandidateDb = "data\vector\rag_mainline_literature_candidate_bge_$SmokeTag.sqlite3"
  $RetrievalResults = "data\eval\rag_mainline_literature_candidate_retrieval_results_$SmokeTag.jsonl"
  $RetrievalReport = "data\eval\rag_mainline_literature_candidate_retrieval_report_$SmokeTag.md"
  $SmokeResults = "data\eval\rag_mainline_literature_candidate_qwen35_smoke_$SmokeTag.jsonl"
  $SmokeReport = "data\eval\rag_mainline_literature_candidate_qwen35_smoke_$SmokeTag.md"
  $FullQwenResults = "data\eval\rag_mainline_literature_candidate_qwen35_results_$SmokeTag.jsonl"
  $FullQwenReport = "data\eval\rag_mainline_literature_candidate_qwen35_report_$SmokeTag.md"
}

function Step($Message) {
  Write-Host ""
  Write-Host "==> $Message"
}

function Invoke-Python($Arguments) {
  & $PythonExe @Arguments
  if ($LASTEXITCODE -ne 0) {
    throw "Python command failed with exit code ${LASTEXITCODE}: $PythonExe $($Arguments -join ' ')"
  }
}

Step "RAG mainline PDF-only candidate build"
Write-Host "Baseline DB:  $BaselineDb"
Write-Host "Preferred query DB: $PreferredQueryDb"
Write-Host "Candidate DB: $CandidateDb"
Write-Host "Official DB:  $OfficialDb"
Write-Host "Python:       $PythonExe"
Write-Host "Model cache:  $env:MODEL_CACHE_DIR"
if ($env:LOCAL_BGE_M3_MODEL) {
  Write-Host "BGE model:    $env:LOCAL_BGE_M3_MODEL"
}
if ($SmokePdfCount -gt 0) {
  Write-Host "Smoke PDFs:   $SmokePdfCount"
}
Write-Host "Policy: this script never overwrites the official DB."

if (-not (Test-Path $BaselineDb)) {
  throw "Baseline DB not found: $BaselineDb"
}

if (-not (Test-Path $QaFile)) {
  throw "QA regression file not found: $QaFile"
}

Step "Register downloaded PDFs"
Invoke-Python @(
  "tools\register_local_pdfs.py",
  "--pdf-dir", $PdfDir,
  "--manifest", $Manifest,
  "--approved-dois", $ApprovedDois,
  "--literature-csv", $LiteratureCsv,
  "--manual-queue", $ManualQueue
)

Step "Convert PDFs with Marker"
$FulltextIngestArgs = @(
  "tools\fulltext_ingest.py",
  "--pdf-converters", "marker",
  "--chunks-out", $LiteratureChunksRaw,
  "--assets-dir", $LiteratureAssets
)
if ($SmokePdfCount -gt 0) {
  $FulltextIngestArgs += @("--limit", $SmokePdfCount)
}
Invoke-Python $FulltextIngestArgs

Step "Extract structured PDF tables"
$ExtractTablesArgs = @(
  "tools\extract_pdf_tables.py",
  "--manifest", $Manifest,
  "--out-dir", $LiteratureTables,
  "--min-rows", "2"
)
if ($SmokePdfCount -gt 0) {
  $ExtractTablesArgs += @("--limit", $SmokePdfCount)
}
Invoke-Python $ExtractTablesArgs

Step "Repair chunks with structured table evidence"
Invoke-Python @(
  "tools\repair_fulltext_chunks.py",
  "--chunks", $LiteratureChunksRaw,
  "--out", $LiteratureChunksRepaired,
  "--tables-dir", $LiteratureTables
)

Step "Build candidate vector DB with local-bge-m3"
Invoke-Python @(
  "tools\vector_store.py",
  "build",
  "--chunks", $LiteratureChunksRepaired,
  "--db", $CandidateDb,
  "--provider", "local-bge-m3",
  "--reset"
)

Step "Run 50-QA retrieval regression on candidate"
$RetrievalEvalArgs = @(
  "tools\eval_fulltext_qa.py",
  "--qa", $QaFile,
  "--db", $CandidateDb,
  "--provider", "local-bge-m3",
  "--top-k", "5",
  "--candidate-k", "60",
  "--out", $RetrievalResults,
  "--report", $RetrievalReport,
  "--scope-doc-k", "$ScopeDocK"
)
if ($DisableScopeRouting) {
  $RetrievalEvalArgs += @("--scope-routing", "off")
}
Invoke-Python $RetrievalEvalArgs

Step "Run Qwen smoke test on candidate"
Invoke-Python @(
  "tools\eval_qwen_rag_generation.py",
  "--qa", $QaFile,
  "--db", $CandidateDb,
  "--provider", "local-bge-m3",
  "--model", $QwenModel,
  "--limit", "$QwenSmokeLimit",
  "--out", $SmokeResults,
  "--report", $SmokeReport
)

if ($RunFullQwen) {
  Step "Run full Qwen generation regression on candidate"
  Invoke-Python @(
    "tools\eval_qwen_rag_generation.py",
    "--qa", $QaFile,
    "--db", $CandidateDb,
    "--provider", "local-bge-m3",
    "--model", $QwenModel,
    "--out", $FullQwenResults,
    "--report", $FullQwenReport
  )
} else {
  Write-Host ""
  Write-Host "Skipped full Qwen regression. Re-run with -RunFullQwen after smoke passes."
}

Write-Host ""
Write-Host "Candidate build complete."
Write-Host "Review reports before promotion:"
Write-Host "  $RetrievalReport"
Write-Host "  $SmokeReport"
if ($RunFullQwen) {
  Write-Host "  $FullQwenReport"
}
Write-Host ""
Write-Host "Manual promotion command, only after review:"
Write-Host "  Copy-Item $CandidateDb $OfficialDb -Force"
