# RAG 检索问答与数据入库 API 文档

## 概览

本 API 提供检索增强生成 (RAG) 服务。它允许用户查询 Milvus 向量数据库以获取相关文档片段，并基于检索到的上下文使用大语言模型 (LLM) 生成回答。同时，提供文件上传和自动解析入库的功能。

## 基础 URL

假设服务在本地端口 8009 运行：
`http://localhost:8009`

## 接口列表

### 1. 查询 / 问答 (QA)

执行语义搜索并生成回答。此接口现在接收 Form 表单数据。

- **URL**: `/query`
- **方法**: `POST`
- **Content-Type**: `application/x-www-form-urlencoded` 或 `multipart/form-data`

#### 请求参数 (Form Data)

| 字段 | 类型 | 必填 | 默认值 | 描述 |
|---|---|---|---|---|
| `question` | string | 是 | - | 用户需要回答的问题。 |
| `collection` | string | 否 | `company_system_compilation` | 要搜索的 Milvus 集合名称。 |
| `top_k` | integer | 否 | `5` | 检索返回的最相关文档片段数量。 |

**调用示例 (Python - requests):**

```python
import requests

url = "http://localhost:8009/query"
# 注意：使用 data 参数发送表单数据
data = {
    "question": "资金的管理办法有哪些？",
    "collection": "system_aaaaaa",
    "top_k": 3
}

response = requests.post(url, data=data)
print(response.json())
```

**调用示例 (cURL):**

```bash
curl -X POST "http://127.0.0.1:8009/query" \
     -F "question=费用支出审批要求？" \
     -F "top_k=5"
```

#### 响应参数 (JSON Response)

| 字段 | 类型 | 描述 |
|---|---|---|
| `question` | string | 原始问题。 |
| `top_k` | integer | 使用的 top_k 值。 |
| `results` | array | 检索到的文档片段列表，包含元数据。 |
| `answer` | string | LLM 基于检索上下文生成的回答。 |

---

### 2. 文件解析与入库 (Ingest)

上传 PDF 文件，自动进行 OCR 识别、切分、向量化并存入 Milvus 数据库。

- **URL**: `/ingest`
- **方法**: `POST`
- **Content-Type**: `multipart/form-data`

#### 请求参数 (Form Data)

| 字段 | 类型 | 必填 | 默认值 | 描述 |
|---|---|---|---|---|
| `file` | file | 是 | - | 需要上传和解析的 PDF 文件。 |
| `collection` | string | 否 | `system_aaaaaa` | 目标 Milvus 集合名称。如果为空，则使用模板默认值。 |
| `template_name` | string | 否 | `system` | 使用的处理规则模板名称（如 "system"）。 |
| `recreate_collection` | boolean | 否 | `False` | 是否重建集合。如果为 True，将删除原有集合及数据！ |

**调用示例 (Python - requests):**

```python
import requests

url = "http://localhost:8009/ingest"
file_path = "path/to/your/document.pdf"

with open(file_path, "rb") as f:
    files = {"file": f}
    data = {
        "collection": "company_system_compilation",
        "recreate_collection": False
    }
    response = requests.post(url, files=files, data=data)

print(response.json())
```

**调用示例 (cURL):**

```bash
curl -X POST "http://127.0.0.1:8009/ingest" \
     -F "file=@/path/to/local/file.pdf" \
     -F "collection=company_system_compilation" \
     -F "recreate_collection=false"
```

#### 响应参数 (JSON Response)

| 字段 | 类型 | 描述 |
|---|---|---|
| `collection` | string | 数据存入的集合名称。 |
| `chunks_count` | integer | 文件切分出的片段总数。 |
| `saved_records` | integer | 成功存入数据库的记录数。 |
| `doc_id` | string | 系统为该文档生成的唯一 ID。 |
