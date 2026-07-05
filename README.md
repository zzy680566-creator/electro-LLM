# RAG 主线

本项目的正式 RAG 主线见 [docs/rag-mainline.md](docs/rag-mainline.md)。

主线定义为两条资料摄取入口汇入同一个 RAG 检索层：

- PDF 文献：`PDF -> Marker -> literature chunks`
- DOC/DOCX 操作手册：`DOCX -> manual ingest -> manual chunks`
- 统一检索：`mainline chunks -> local-bge-m3 -> SQLite vector DB -> qwen3.5/Ollama`

# 电泳大模型 MVP

这是一个可本地演示的电泳技术助手原型，用来展示“电泳文献知识 + 企业仪器指南 + 故障排查”的初步产品形态。

## 当前能力

- 中文客户问题输入
- 问题类型识别：实验现象、仪器故障、安全风险、售后支持
- 内置示例知识库检索
- 生成可能原因、排查步骤、追问信息和引用来源
- 无需安装依赖，浏览器即可运行

## 使用方式

直接打开 `index.html`，或在本目录启动本地服务：

```powershell
python -m http.server 8080
```

然后访问：

```text
http://localhost:8080
```

## 后续可替换为真实系统的部分

- 将 `app.js` 中的 `knowledgeBase` 替换为说明书、SOP、FAQ、文献切片
- 将关键词检索替换为向量数据库检索
- 将模板回答替换为大模型 API 生成
- 接入客户工单、仪器型号、耗材兼容表和维修记录
