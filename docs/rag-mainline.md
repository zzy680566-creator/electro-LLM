# RAG 主线定义

本文档定义本项目的正式 RAG 主线。目标是把不同格式的资料用不同入口解析，但最终统一到同一个 chunk schema、同一个向量库和同一个检索问答流程。

## 主线结论

正式主线分两条摄取入口，汇入一个 RAG 检索层：

```text
PDF 文献
  -> Marker
  -> literature chunks
  -> mainline chunks

DOC/DOCX 操作手册
  -> DOCX manual ingest
  -> manual chunks
  -> mainline chunks

mainline chunks
  -> local-bge-m3 embedding
  -> SQLite vector DB
  -> RAG retrieval
  -> qwen3.5 via Ollama
```

## 2026-07-03 当前查询库

实际查询默认使用通过 Thermo Fisher FAQ + 手册业务 smoke 的 preferred candidate：

```text
data/vector/rag_mainline_literature_plus_thermofisher_20260703_bge.sqlite3
```

回滚版本保留为 2026-06-30 frozen 文献主库：

```text
data/vector/rag_mainline_literature_frozen_20260630_bge.sqlite3
```

本次切换只改变默认查询入口，不覆盖 frozen 主库。若业务查询出现明显回归，可在命令中显式传入 `--db data/vector/rag_mainline_literature_frozen_20260630_bge.sqlite3` 回滚。

## 2026-06-09 固定决策

本次主线固定按以下规则执行：

- 本轮 90 篇扩充只处理 PDF 文献。
- DOC/DOCX 操作手册入口保留在主线定义中，但不进入本轮 pipeline。
- PDF 文献解析器固定为 Marker，不启用 `pymupdf4llm` fallback 作为正式路径。
- 结构化表格增强正式纳入 PDF 主线。
- candidate 测试通过前禁止覆盖正式库。
- 历史 baseline 固定为 `data/vector/fulltext_10pdf_bge_pdfplumber.sqlite3`。
- `QA.txt` 的 50 QA 继续作为第一阶段回归集。
- Qwen 生成测试先跑 `--limit 5` smoke，通过后再显式跑全量。
- 正式库晋升必须手动执行，不在 pipeline 脚本中自动执行。

## 两条入口

### 入口 A: PDF 文献

PDF 文献只走 Marker 主线。`pymupdf4llm`、`pdfplumber` 等路线保留为实验或诊断工具，不作为正式入库路径。

输入：

- `data/fulltext/downloads/*.pdf`
- `data/fulltext/download_manifest.csv`
- `data/raw/literature_records.csv`

工具：

- `tools/register_local_pdfs.py`
- `tools/fulltext_ingest.py --pdf-converters marker`

主线产物：

- `data/processed/literature_marker_chunks.jsonl`
- `data/fulltext/assets_literature_marker/`

推荐命令：

```powershell
python tools\register_local_pdfs.py `
  --pdf-dir data\fulltext\downloads `
  --manifest data\fulltext\download_manifest.csv `
  --approved-dois data\processed\approved_dois.txt `
  --literature-csv data\raw\literature_records.csv `
  --manual-queue data\fulltext\manual_queue.csv

python tools\fulltext_ingest.py `
  --pdf-converters marker `
  --chunks-out data\processed\literature_marker_chunks.jsonl `
  --assets-dir data\fulltext\assets_literature_marker
```

PDF 文献 chunk 必须能保留这些语义：

- DOI、PMID、题名、来源 URL
- converter 为 `marker`
- 章节、图、表、方法、结果等 chunk 类型
- 图表资产路径和 caption 上下文

PDF 文献切分不是单纯按字符数切块。主线继承现有的 PDF 后处理策略：

- Marker 先把 PDF 转成 Markdown，并导出图片资产。
- `fulltext_ingest.py` 按 Markdown 标题分节，再按 `chunk-size` / `chunk-overlap` 切长段。
- `classify_chunk()` 会把 chunk 标成 `abstract`、`methods`、`results`、`table`、`figure_context`、`front_matter` 等类型。
- `repair_fulltext_chunks.py` 会修正表格续页、图表 caption、纯图片 chunk 和文本质量 metadata。
- 对 Markdown 表格，会额外生成 `table_row_evidence` 和 `table_column_evidence`，方便按行或按列召回。
- 对图片和图注，会额外生成 `figure_evidence` 和 `figure_bundle_evidence`，把图注、正文提及和图片资产绑定起来。
- 对方法参数段，会额外生成 `method_evidence`，突出电压、电流、缓冲液、胶浓度、时间、温度等实验条件。
- 如先运行 `extract_pdf_tables.py` 得到结构化表格 JSON，再调用 `repair_fulltext_chunks.py --tables-dir ...`，还可以生成 `pdf_table_full_evidence`、`pdf_table_row_evidence` 和 `pdf_table_extreme_evidence`。

因此主线中的 “PDF -> Marker -> literature chunks” 包含 Marker 转换和 evidence repair 两层含义：Marker 负责解析版面和资产，repair 负责把表格、图注和方法参数变成更容易检索的 RAG 证据块。

### 入口 B: DOC/DOCX 操作手册

DOC/DOCX 操作手册不走 Marker。默认入口使用 `ingest_docx_manual.py`，因为它直接解析 DOCX 包，轻依赖、可复现。`ingest_docling_manual.py` 和 `ingest_fused_manual.py` 可作为增强入口，但不改变主线产物格式。

输入：

- `data/manuals/*.docx`

工具：

- `tools/ingest_docx_manual.py`

主线产物：

- `data/processed/manuals_docx_chunks.jsonl`
- `data/assets/manuals_docx/`

推荐命令示例：

```powershell
python tools\ingest_docx_manual.py `
  data\manuals\mfia_v100332.docx `
  --out data\processed\manuals_docx_chunks.jsonl `
  --assets-dir data\assets\manuals_docx `
  --doc-id mfia_v100332 `
  --title "MFA 100 PLUS 用户使用说明书 V1.00.332" `
  --instrument "MFA 100 PLUS" `
  --version "V1.00.332"
```

操作手册 chunk 必须能保留这些语义：

- 仪器型号、手册版本、章节路径
- 操作步骤、维护流程、故障排查、安全警告、参数表
- 图片、表格、嵌入对象资产路径
- 原始手册文件路径

## 统一 chunk 契约

两条入口最终都必须输出 JSONL，每行一个 chunk，并兼容 `tools/vector_store.py`：

```json
{
  "chunk_id": "stable-id",
  "record_id": "stable-document-id",
  "source": "literature_pdf or instrument_manual",
  "title": "document title",
  "text": "chunk text",
  "metadata": {
    "source_type": "literature_pdf or instrument_manual",
    "domain": "literature or instrument_manual",
    "ingest_pipeline": "mainline",
    "parser": "marker or docx_manual",
    "chunk_type": "abstract/body/table/figure_context/methods/procedure/warning/etc"
  }
}
```

当前脚本已经具备兼容的顶层字段。后续优化应优先补齐 `metadata.source_type`、`metadata.ingest_pipeline` 和 `metadata.parser`，而不是改变顶层 schema。

## 汇入同一个 RAG 检索

PDF-only 文献主线的正式 chunks 文件是：

```text
data/processed/literature_marker_chunks_repaired.jsonl
```

完整文献 + 手册统一入口文件预留为：

```text
data/processed/rag_mainline_chunks.jsonl
```

它将来由 PDF 文献 chunks 和操作手册 chunks 合并得到：

```powershell
Get-Content `
  data\processed\literature_marker_chunks_repaired.jsonl, `
  data\processed\manuals_docx_chunks.jsonl |
  Set-Content -Encoding utf8 data\processed\rag_mainline_chunks.jsonl
```

本轮 PDF-only 主线采用 candidate 库先行：

```text
data/vector/rag_mainline_literature_candidate_bge.sqlite3
```

测试通过后，手动晋升为正式文献库：

```text
data/vector/rag_mainline_literature_bge.sqlite3
```

完整文献 + 手册统一正式库预留为：

```text
data/vector/rag_mainline_bge.sqlite3
```

PDF-only candidate 建库命令：

```powershell
python tools\vector_store.py build `
  --chunks data\processed\literature_marker_chunks_repaired.jsonl `
  --db data\vector\rag_mainline_literature_candidate_bge.sqlite3 `
  --provider local-bge-m3 `
  --reset
```

正式库晋升命令必须手动执行：

```powershell
Copy-Item `
  data\vector\rag_mainline_literature_candidate_bge.sqlite3 `
  data\vector\rag_mainline_literature_bge.sqlite3 `
  -Force
```

统一检索命令：

```powershell
python tools\vector_store.py search `
  "SDS-PAGE 条带拖尾，同时仪器运行电流异常时如何排查？" `
  --db data\vector\rag_mainline_literature_candidate_bge.sqlite3 `
  --provider local-bge-m3 `
  --top-k 8
```

统一问答命令：

```powershell
python tools\rag_answer.py `
  --provider local-bge-m3 `
  --model qwen3.5:9b `
  --show-context `
  "SDS-PAGE 条带拖尾，同时仪器运行电流异常时如何排查？"
```

## 检索策略

第一阶段主线只使用一个 SQLite 向量库。所有 chunk 一起召回，然后在 rerank 阶段根据问题类型加权：

- 实验现象、论文方法、文献数据：优先 `source_type=literature_pdf`
- 仪器操作、故障码、维护、安全警告：优先 `source_type=instrument_manual`
- 混合问题：同时保留两类来源，答案中分开引用和表述

生成答案时必须避免把论文结论直接写成仪器操作规程，也必须避免把厂商手册里的操作限制写成普适科研结论。

## Scope-Aware Retrieval Policy

Mainline retrieval uses question routing before second-stage reranking.

- Open/global questions search the full vector store.
- Method and condition questions receive soft type/entity boosts but are not forced to a gold DOI.
- Context-bound figure/table questions receive figure/table reference and entity-completeness boosts.
- Explicit DOI questions may use hard document scope.

Evaluation reports two complementary metrics:

- Gold evidence recall: whether the QA evidence quote is retrieved.
- Answerability: whether Top5 contains enough evidence to answer the question, allowing alternate sources for non-context-bound questions.

For figure-caption questions, the reranker rewards exact figure references, lane/sample/buffer entities, numeric/unit overlap, and same-DOI results/body explanations when the question asks for interpretation rather than caption text alone.

## 评测主线

检索评测：

```powershell
python tools\eval_fulltext_qa.py `
  --qa QA.txt `
  --db data\vector\rag_mainline_literature_candidate_bge.sqlite3 `
  --provider local-bge-m3 `
  --top-k 5 `
  --candidate-k 60 `
  --out data\eval\rag_mainline_literature_candidate_retrieval_results.jsonl `
  --report data\eval\rag_mainline_literature_candidate_retrieval_report.md
```

Qwen smoke 生成评测：

```powershell
python tools\eval_qwen_rag_generation.py `
  --qa QA.txt `
  --db data\vector\rag_mainline_literature_candidate_bge.sqlite3 `
  --provider local-bge-m3 `
  --model qwen3.5:9b `
  --limit 5 `
  --out data\eval\rag_mainline_literature_candidate_qwen35_smoke.jsonl `
  --report data\eval\rag_mainline_literature_candidate_qwen35_smoke.md
```

## 命名规则

正式主线产物使用 `mainline` 或明确入口名称：

- PDF 文献 Marker 原始 chunks: `data/processed/literature_marker_chunks.jsonl`
- PDF 文献正式入库 chunks: `data/processed/literature_marker_chunks_repaired.jsonl`
- 当前冻结文献 chunks baseline: `data/processed/literature_marker_chunks_repaired_frozen_20260630.jsonl`
- 手册 chunks: `data/processed/manuals_docx_chunks.jsonl`
- 合并 chunks: `data/processed/rag_mainline_chunks.jsonl`
- 历史 baseline 库: `data/vector/fulltext_10pdf_bge_pdfplumber.sqlite3`
- PDF 文献 candidate 库: `data/vector/rag_mainline_literature_candidate_bge.sqlite3`
- PDF 文献正式库: `data/vector/rag_mainline_literature_bge.sqlite3`
- 当前 preferred 查询库: `data/vector/rag_mainline_literature_plus_thermofisher_20260703_bge.sqlite3`
- 当前冻结文献向量库 baseline: `data/vector/rag_mainline_literature_frozen_20260630_bge.sqlite3`
- 当前冻结文献向量库 manifest: `data/vector/rag_mainline_literature_frozen_20260630_manifest.json`
- 主线检索报告: `data/eval/rag_mainline_literature_candidate_retrieval_report.md`
- 主线 Qwen smoke 报告: `data/eval/rag_mainline_literature_candidate_qwen35_smoke.md`

## 2026-06-30 文献库冻结

为后续知识库分层固定一个不可变的 literature-only baseline，本轮将当前最新文献向量库复制为：

```text
data/vector/rag_mainline_literature_frozen_20260630_bge.sqlite3
```

对应 chunks 快照为：

```text
data/processed/literature_marker_chunks_repaired_frozen_20260630.jsonl
```

冻结元数据记录在：

```text
data/vector/rag_mainline_literature_frozen_20260630_manifest.json
```

后续新增 FAQ、SOP、厂商手册、公开 protocol 或 synthetic FAQ 层时，不要覆盖该冻结库。需要更新文献 baseline 时，应创建新的 `frozen_YYYYMMDD` 文件和 manifest。

## 一键候选流程

本轮固定的 PDF-only candidate pipeline 是：

```powershell
powershell -ExecutionPolicy Bypass -File tools\run_rag_mainline.ps1
```

它会执行：

```text
register_local_pdfs
-> fulltext_ingest --pdf-converters marker
-> extract_pdf_tables
-> repair_fulltext_chunks --tables-dir
-> vector_store build candidate
-> eval_fulltext_qa with 50 QA
-> eval_qwen_rag_generation --limit 5
```

Qwen smoke 通过后，再显式运行全量 Qwen：

```powershell
powershell -ExecutionPolicy Bypass -File tools\run_rag_mainline.ps1 -RunFullQwen
```

该脚本不会自动覆盖正式库。正式晋升只允许人工执行 `Copy-Item`。

历史实验产物如 `pdfplumber`、`pymupdf4llm`、`optimized`、`evidence` 可以保留，但不再作为默认主线命名。

## 当前边界

- PDF 主线已经可以用 Marker 跑通。
- DOCX 手册主线可以用 `ingest_docx_manual.py` 跑通。
- 当前 `rag_answer.py` 面向单个 SQLite 库，因此主线选择“合并 chunks 后建一个统一库”。
- 后续可以增加专门的 merge/normalize 脚本，把 `metadata.source_type` 等字段自动补齐。
