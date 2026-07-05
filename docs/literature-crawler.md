# 电泳文献采集工具

这个工具用于为后续 RAG 知识库准备电泳相关文献资料。当前版本抓取公开 API 的文献元数据和摘要，不抓取付费全文。

## 支持来源

- PubMed：适合生物医学、电泳实验方法、蛋白和核酸相关文献
- Crossref：适合 DOI 元数据、期刊来源和跨出版商检索

## 快速运行

在项目根目录执行：

```powershell
python tools/literature_crawler.py --max-results 20 --source all --email your_email@example.com
```

也可以指定关键词：

```powershell
python tools/literature_crawler.py `
  -q "SDS-PAGE band smearing troubleshooting" `
  -q "agarose gel electrophoresis no bands DNA" `
  --max-results 30 `
  --source all `
  --email your_email@example.com
```

`--email` 不是必填，但建议提供，便于公共 API 识别合规使用者。

## 输出文件

默认输出到 `data/raw/`：

- `literature_records.jsonl`：标准化文献记录，适合入库
- `literature_records.csv`：方便人工筛选和审阅
- `rag_chunks.jsonl`：面向 RAG 的文本块，可直接送去 embedding

`rag_chunks.jsonl` 的单条结构示例：

```json
{
  "chunk_id": "pubmed:123456:chunk:1",
  "record_id": "pubmed:123456",
  "source": "pubmed",
  "title": "Example title",
  "text": "Title: ... Abstract: ...",
  "metadata": {
    "journal": "Example Journal",
    "year": "2024",
    "doi": "10.xxxx/example",
    "pmid": "123456",
    "url": "https://pubmed.ncbi.nlm.nih.gov/123456/",
    "query": "SDS-PAGE troubleshooting",
    "keywords": ["electrophoresis", "sds-page"]
  }
}
```

## 推荐采集主题

- `SDS-PAGE band smearing troubleshooting`
- `protein electrophoresis band distortion overheating`
- `agarose gel electrophoresis no bands DNA troubleshooting`
- `capillary electrophoresis migration time drift`
- `gel electrophoresis buffer voltage current optimization`
- `electrophoresis safety high voltage buffer`

## 后续 RAG 流程

建议流程：

```text
literature_records.jsonl
  ↓ 人工筛选低质量记录
rag_chunks.jsonl
  ↓ embedding
向量数据库
  ↓ 按问题检索
大模型生成回答并引用 chunk metadata
```

正式生产时建议增加：

- PDF 全文下载和解析，仅处理开放获取或已授权资料
- 文献去重和人工审核状态
- 主题标签体系，例如 SDS-PAGE、琼脂糖、毛细管电泳、仪器安全
- 与企业仪器说明书、SOP、FAQ 使用同一套 chunk schema

## 按人工审查结果过滤 chunks

如果你已经在 `literature_records.csv` 中新增了 `refined_recommendation` 列，并把建议入库的文献标记为 `A-建议入库`，可以运行：

```powershell
python tools/filter_approved_chunks.py `
  --reviewed-csv data/raw/literature_records.csv `
  --chunks data/raw/rag_chunks.jsonl `
  --out data/processed/approved_rag_chunks.jsonl
```

输出文件：

```text
data/processed/approved_rag_chunks.jsonl
```

这个文件就是下一步生成 embedding 和写入向量数据库的推荐输入。

## 生成 embedding 并写入本地向量库

先用已审核通过的 chunks 建库：

```powershell
python tools/vector_store.py build `
  --chunks data/processed/approved_rag_chunks.jsonl `
  --db data/vector/electrophoresis_chunks.sqlite3 `
  --reset
```

默认使用零依赖的本地 hash embedding，适合验证完整 RAG 数据流。建库后可以检索测试：

```powershell
python tools/vector_store.py search "SDS-PAGE 条带拖尾怎么办" `
  --db data/vector/electrophoresis_chunks.sqlite3 `
  --top-k 5
```

如果后续要接真实 embedding 服务，可以使用 OpenAI-compatible 接口：

```powershell
$env:OPENAI_API_KEY="你的 API Key"
$env:OPENAI_BASE_URL="https://api.openai.com/v1"
$env:OPENAI_EMBEDDING_MODEL="text-embedding-3-small"

python tools/vector_store.py build `
  --provider openai-compatible `
  --chunks data/processed/approved_rag_chunks.jsonl `
  --db data/vector/electrophoresis_chunks.sqlite3 `
  --reset
```

本地向量库是 SQLite 文件，包含：

- `chunks`：chunk 文本、来源 metadata、embedding
- `store_info`：embedding provider、维度、来源文件和更新时间

## 本地部署 bge-m3

推荐新建 Python 3.10 或 3.11 环境。当前项目机器上的 Python 3.13 可能会遇到 PyTorch 兼容问题。

使用 conda 的示例：

```powershell
conda create -n electro-rag python=3.11 -y
conda activate electro-rag
pip install -r requirements-bge-m3.txt
```

首次运行会从 Hugging Face 下载 `BAAI/bge-m3` 模型。可以通过环境变量指定模型路径或设备：

```powershell
$env:LOCAL_BGE_M3_MODEL="BAAI/bge-m3"
$env:LOCAL_BGE_M3_DEVICE="cuda"
```

如果你已经提前把模型下载到本地，也可以把 `LOCAL_BGE_M3_MODEL` 指向本地模型目录：

```powershell
$env:LOCAL_BGE_M3_MODEL="D:\models\bge-m3"
```

用本地 bge-m3 重建向量库：

```powershell
python tools/vector_store.py build `
  --provider local-bge-m3 `
  --chunks data/processed/approved_rag_chunks.jsonl `
  --db data/vector/electrophoresis_chunks.sqlite3 `
  --reset
```

检索时也必须使用同一个 provider：

```powershell
python tools/vector_store.py search "SDS-PAGE 条带拖尾怎么办" `
  --provider local-bge-m3 `
  --db data/vector/electrophoresis_chunks.sqlite3 `
  --top-k 5
```

如果有 NVIDIA GPU，并且 PyTorch 已正确安装 CUDA 版本，可以设置：

```powershell
$env:LOCAL_BGE_M3_DEVICE="cuda"
```

注意：本地 bge-m3 第一次加载模型会比较慢；项目默认会优先使用 CUDA，只有在没有可用 CUDA 时才回退到 CPU。
