import os
import sys
import json
import uuid
import shutil
import logging
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, HTTPException, Form, UploadFile, File
from pydantic import BaseModel
import numpy as np
import pdfplumber

# 导入 PaddleOCR 和其他辅助库
import io
import base64
from paddleocr import PaddleOCR
import PIL.Image

if not hasattr(PIL.Image, 'ANTIALIAS'):
    setattr(PIL.Image, 'ANTIALIAS', PIL.Image.LANCZOS)

print("PaddleOCR imported successfully")

# 设置项目根目录，以便导入 core 和 models 模块
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# 导入配置和核心功能模块
import config as config
from config import LLM_OPENAI_MODEL, LLM_OPENAI_API_KEY, LLM_OPENAI_BASE_URL
from core.database import MilvusConnector
from core.llm_processor import LLMProcessor
from models.schemas import VectorEnrichmentRule, ChunkingRule
from core.rule_templates import get_template
from core.chunker import Chunker, Document

# ------------------------------
# 导入 invoice_model 模块
# ------------------------------
tests_dir = os.path.join(project_root, 'tests')
if tests_dir not in sys.path:
    sys.path.insert(0, tests_dir)

from invoice_model import InvoiceRecognizer

# ------------------------------
# 日志配置
# ------------------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("RAG_API")

# ------------------------------
# 初始化 FastAPI 应用
# ------------------------------
app = FastAPI(title="RAG 检索问答与数据入库 API")


# ------------------------------
# 定义响应数据模型
# ------------------------------
class QueryResponse(BaseModel):
    question: str
    top_k: int
    results: List[Dict[str, Any]]
    answer: str


class IngestResponse(BaseModel):
    collection: str
    chunks_count: int
    saved_records: int
    doc_id: str


class InvoiceRecognitionResponse(BaseModel):
    invoice_type: str
    bill_number: str
    bill_date: str
    issuer_name: str
    issuer_tax_id: str
    issuer_address: str
    gross_amount: str
    total_tax: str
    tip_amount: str
    discount_amount: str
    currency_code: str
    Kind: str


# ------------------------------
# 辅助函数
# ------------------------------
def truncate(s: str, n: int) -> str:
    if not isinstance(s, str):
        return ""
    if len(s) <= n:
        return s
    return s[:n] + "..."


def build_context(results: List[Dict[str, Any]], limit_per_text: int = 800) -> str:
    parts: List[str] = []
    for i, r in enumerate(results, 1):
        tp = ""
        md = r.get("source_metadata") or {}
        if isinstance(md, dict):
            tp = md.get("title_path") or ""
        text = truncate(r.get("text") or "", limit_per_text)
        parts.append(f"[{i}] {tp}\n{text}")
    return "\n\n".join(parts)


def generate_answer(question: str, contexts: str) -> str:
    dummy_rule = VectorEnrichmentRule(
        prompt="",
        output_schema={"type": "object"},
        vectorize_fields=[]
    )
    llm = LLMProcessor(dummy_rule)

    sys_msg = "你是一名面向企业内部制度与业务的助手。仅依据提供的检索片段回答，保持客观、具体、可执行，必要时列出要点。"
    user_msg = f"问题：{question}\n\n检索片段：\n{contexts}\n\n请基于以上片段作答。若信息不足，请明确指出不足之处。"

    messages = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg}
    ]

    content = llm._call_llm_api(messages, max_tokens=1024)
    return content or ""


def make_synthetic_doc(rule: VectorEnrichmentRule, vector_data: Dict[str, Any], chunk_text: str) -> str:
    if rule and rule.vectorization_template:
        ctx = {**vector_data, "text": chunk_text}
        try:
            return rule.vectorization_template.format(**ctx)
        except Exception:
            pass
    if rule and rule.vectorize_fields:
        parts: List[str] = []
        for f in rule.vectorize_fields:
            if f == "text":
                parts.append(chunk_text)
            elif f in vector_data:
                parts.append(str(vector_data.get(f, "")))
        return "\n".join(parts) if parts else chunk_text
    return chunk_text


def extract_pdf_text_ocr(pdf_path: str):
    print("Initializing PaddleOCR...")
    ocr = PaddleOCR(use_textline_orientation=True, lang="ch")

    dummy_rule = VectorEnrichmentRule(prompt="", output_schema={"type": "object"}, vectorize_fields=[])
    llm_processor = LLMProcessor(
        rule=dummy_rule,
        model=LLM_OPENAI_MODEL,
        api_key=LLM_OPENAI_API_KEY,
        base_url=LLM_OPENAI_BASE_URL
    )

    pages_text: List[str] = []

    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages):
            print(f"Processing page {page_num + 1}/{len(pdf.pages)}...")
            try:
                img = page.to_image(resolution=300).original
                img_np = np.array(img)
                try:
                    result = ocr.ocr(img_np, cls=True)
                    page_content_list = []
                    if result and result[0]:
                        for line in result[0]:
                            text = line[1][0]
                            page_content_list.append(text)
                    page_content = "\n".join(page_content_list)
                except Exception as e:
                    print(f"PaddleOCR error on page {page_num + 1}: {e}")
                    page_content = ""

                table_content = ""
                try:
                    buffered = io.BytesIO()
                    img.save(buffered, format="JPEG")
                    img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')

                    messages = [
                        {"role": "system", "content": "你是一名擅长识别图片内容的助手，能够提取图片中的表格信息。"},
                        {
                            "role": "user",
                            "content": [
                                {"type": "text",
                                 "text": "请识别图片中的所有表格，并将它们转换为Markdown格式。请只返回表格内容，忽略其他文本。如果没有表格，请返回空字符串。返回的内容必须是纯粹的Markdown文本，不应包含任何额外的说明、注释、代码块标记。"},
                                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_base64}"}}
                            ]
                        }
                    ]

                    table_content = llm_processor._call_llm_api(messages)
                except Exception as e:
                    print(f"LLM table extraction error on page {page_num + 1}: {e}")

                final_page_text = page_content
                if table_content and table_content.strip():
                    final_page_text += f"\n\n[Extracted Tables]\n{table_content}"

                pages_text.append(final_page_text)

            except Exception as e:
                print(f"Error processing page {page_num + 1}: {e}")
                t = page.extract_text() or ""
                if t:
                    pages_text.append(t)

    content = "\n".join(pages_text)
    structure: List[Dict[str, Any]] = []
    return content, structure


async def process_ingestion_task(
        file: Optional[UploadFile],
        collection: str,
        template_name: str,
        recreate_collection: bool,
        use_default_if_none: bool = True,
        custom_file_path: Optional[str] = None
) -> IngestResponse:
    should_cleanup = False
    temp_file_path = ""
    file_name = ""

    try:
        print(f"Received ingest request. Collection: {collection}, Template: {template_name}")

        if file is None:
            if custom_file_path:
                temp_file_path = custom_file_path
                file_name = os.path.basename(temp_file_path)
                print(f"Using custom file: {temp_file_path}")

                if not os.path.exists(temp_file_path):
                    raise HTTPException(status_code=400, detail=f"Custom file not found at {temp_file_path}")
            elif use_default_if_none:
                current_dir = os.path.dirname(os.path.abspath(__file__))
                default_file_path = os.path.join(current_dir, config.DATA_ROOT_PATH)
                temp_file_path = os.path.abspath(default_file_path)
                file_name = os.path.basename(default_file_path)
                print(f"No file uploaded. Using default file: {temp_file_path}")

                if not os.path.exists(temp_file_path):
                    raise HTTPException(status_code=400, detail=f"Default file not found at {temp_file_path}")
            else:
                raise HTTPException(status_code=400, detail="File is required in this mode.")
        else:
            temp_file_path = f"temp_{uuid.uuid4()}.pdf"
            should_cleanup = True
            file_name = file.filename
            with open(temp_file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            print(f"File saved to {temp_file_path}")

        try:
            rule_dict = get_template(template_name)
        except ValueError as ve:
            raise HTTPException(status_code=400, detail=str(ve))

        chunk_rule_cfg = (rule_dict.get("chunking_rules") or [])[0]
        ve_rule_cfg = rule_dict.get("knowledge_extraction", {}).get("extraction_templates", {}).get("default")

        if not chunk_rule_cfg or not ve_rule_cfg:
            raise HTTPException(status_code=500,
                                detail="规则模板配置缺失 chunking_rules 或 extraction_templates.default")

        chunk_rule = ChunkingRule(**chunk_rule_cfg)
        ve_rule = VectorEnrichmentRule(**ve_rule_cfg)

        target_collection = collection if collection else (rule_dict.get("collection_name") or "system_aaaaaa")
        schema_config = rule_dict.get("milvus_schema_config")

        print("Starting OCR extraction...")
        content, structure = extract_pdf_text_ocr(temp_file_path)
        print(f"OCR finished. Content length: {len(content)}")
        if not content:
            raise HTTPException(status_code=400, detail="无法从文件中提取到文本内容")

        doc_id = f"doc_{uuid.uuid4()}"
        document = Document(doc_id=doc_id, file_name=file_name, content=content, structure=structure)
        chunker = Chunker(chunk_rule)
        chunks = chunker.chunk(document)

        processor = LLMProcessor(ve_rule)
        records: List[Dict[str, Any]] = []

        print(f"Starting processing {len(chunks)} chunks with LLM extraction...")

        for i, ch in enumerate(chunks):
            print(f"Processing chunk {i + 1}/{len(chunks)}...")
            try:
                extracted = processor.process(ch.text)
            except Exception as e:
                print(f"Error extracting metadata for chunk {ch.chunk_id}: {e}")
                extracted = {
                    "subject": ch.metadata.get("clean_title") or ch.metadata.get("title", ""),
                    "summary": ch.text[:200],
                    "defined_concepts": [],
                    "involved_roles": [],
                    "key_processes_or_actions": [],
                    "cited_documents": []
                }

            synthetic_doc = make_synthetic_doc(ve_rule, extracted, ch.text)
            emb = processor.get_embedding(synthetic_doc)

            try:
                sm = json.loads(ch.source_metadata.json()) if ch.source_metadata else {}
            except Exception:
                sm = {}

            rec = {
                "chunk_id": ch.chunk_id,
                "doc_id": document.doc_id,
                "text": ch.text,
                "source_metadata": sm,
                "vector_data": extracted,
                "embedding": emb,
            }
            records.append(rec)

        milvus = MilvusConnector()
        if recreate_collection:
            milvus.drop_collection(target_collection)

        milvus.get_or_create_collection(target_collection, schema_config=schema_config)
        milvus.save_records(target_collection, records, schema_config=schema_config)

        return IngestResponse(
            collection=target_collection,
            chunks_count=len(chunks),
            saved_records=len(records),
            doc_id=doc_id
        )

    except Exception as e:
        print(f"Error processing ingest: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        if should_cleanup and os.path.exists(temp_file_path):
            os.remove(temp_file_path)


# ------------------------------
# 原有接口
# ------------------------------
@app.post("/query", response_model=QueryResponse)
async def query_endpoint(
        question: str = Form(..., description="用户提出的问题"),
        collection: str = Form("system_aaaaaa", description="Milvus 集合名称"),
        top_k: int = Form(5, description="检索返回的最相关片段数量")
):
    try:
        milvus = MilvusConnector()
        results = milvus.search(
            collection_name=collection,
            query_text=question,
            top_k=top_k
        )
        ctx = build_context(results)
        ans = generate_answer(question, ctx)
        return QueryResponse(
            question=question,
            top_k=top_k,
            results=results,
            answer=ans
        )
    except Exception as e:
        print(f"Error processing query: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest", response_model=IngestResponse)
async def ingest_endpoint(
        file: Optional[UploadFile] = File(None, description="需要上传和解析的 PDF 文件"),
        collection: str = Form("company_system_compilation", description="目标 Milvus 集合名称"),
        template_name: str = Form("system", description="使用的处理规则模板名称"),
        recreate_collection: bool = Form(False, description="是否重建集合（清除旧数据）")
):
    return await process_ingestion_task(
        file=file,
        collection=collection,
        template_name=template_name,
        recreate_collection=recreate_collection,
        use_default_if_none=True
    )


@app.post("/ingest_strict", response_model=IngestResponse)
async def ingest_endpoint_strict(
        file: UploadFile = File(..., description="需要上传和解析的 PDF 文件 (必填)"),
        collection: str = Form("company_system_compilation", description="目标 Milvus 集合名称"),
        template_name: str = Form("system", description="使用的处理规则模板名称"),
        recreate_collection: bool = Form(False, description="是否重建集合（清除旧数据）")
):
    return await process_ingestion_task(
        file=file,
        collection=collection,
        template_name=template_name,
        recreate_collection=recreate_collection,
        use_default_if_none=False
    )


@app.get("/ingest_auto", response_model=IngestResponse)
async def ingest_auto_endpoint():
    target_file = r"d:\WORK_temporary_file\rag_tool_zhong_xing2\rag_tool6\tests\制度汇编（2025版）电子版定稿.pdf"
    return await process_ingestion_task(
        file=None,
        collection="company_system_compilation",
        template_name="system",
        recreate_collection=False,
        use_default_if_none=False,
        custom_file_path=target_file
    )


# ------------------------------
# 新增发票识别接口
# ------------------------------
@app.post("/recognize_invoice", response_model=InvoiceRecognitionResponse)
async def recognize_invoice_endpoint(
        file: UploadFile = File(..., description="境外发票文件（支持 PDF / 图片）")
):
    """
    境外差旅费发票识别接口
    支持美国、日本、韩国、香港的住宿费/交通费发票（PDF/图片）。
    使用 Qwen2.5-VL-72B-Instruct 视觉大模型进行端到端结构化提取。
    """
    temp_file_path = f"temp_invoice_{uuid.uuid4()}.pdf"
    try:
        # 保存上传文件
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        logger.info(f"发票文件已保存至临时路径: {temp_file_path}")

        # 调用识别器
        recognizer = InvoiceRecognizer()
        result = recognizer.recognize(temp_file_path)

        # 返回 JSON 结果
        return InvoiceRecognitionResponse(**result)

    except ValueError as e:
        logger.error(f"文件格式不支持: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("发票识别过程中发生错误")
        raise HTTPException(status_code=500, detail=f"识别失败: {str(e)}")
    finally:
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)
            logger.info(f"临时文件已删除: {temp_file_path}")


# ------------------------------
# 启动入口
# ------------------------------
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8006)