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
