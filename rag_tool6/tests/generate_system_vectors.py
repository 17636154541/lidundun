import os
import sys
import uuid
import json
from typing import List, Dict, Any

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from core.rule_templates import get_template
from models.schemas import ChunkingRule, VectorEnrichmentRule
from core.chunker import Chunker, Document
from core.llm_processor import LLMProcessor
from core.database import MilvusConnector
from config import LLM_OPENAI_MODEL, LLM_OPENAI_API_KEY, LLM_OPENAI_BASE_URL
from core.document_parser import LegalDocParser, StructerType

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

def main():
    pdf_path = r"D:\WORK_temporary_file\rag_tool_zhong_xing2\rag_tool6\tests\制度汇编（2025版）电子版定稿.pdf"
    if len(sys.argv) >= 2:
        pdf_path = sys.argv[1]
    if not os.path.exists(pdf_path):
        print(f"File not found: {pdf_path}")
        sys.exit(1)

    rule_dict = get_template("system")
    chunk_rule_cfg = (rule_dict.get("chunking_rules") or [])[0]
    ve_rule_cfg = rule_dict.get("knowledge_extraction", {}).get("extraction_templates", {}).get("default")
    if not chunk_rule_cfg or not ve_rule_cfg:
        print("System rule missing chunking_rules or extraction_templates.default")
        sys.exit(1)

    chunk_rule = ChunkingRule(**chunk_rule_cfg)
    ve_rule = VectorEnrichmentRule(**ve_rule_cfg)
    collection_name = rule_dict.get("collection_name") or "system_aaaaaa"
    recreate_collection = bool(rule_dict.get("recreate_collection", False))
    schema_config = rule_dict.get("milvus_schema_config")

    doc_name = os.path.basename(pdf_path)
    
    # Use LegalDocParser consistent with aa.py
    parser = LegalDocParser()
    try:
        print(f"Parsing document: {doc_name}")
        parse_result = parser.parse_file(
            structer_type=StructerType.GENERAL,
            doc_name=doc_name,
            file_path=pdf_path
        )
        content = parse_result.get('source_content', '')
        structure = parse_result.get('structure', [])
        print(f"Document parsed successfully. Content length: {len(content)}")
    except Exception as e:
        print(f"Error parsing document: {e}")
        sys.exit(1)

    if not content:
        print("Parsed content is empty")
        sys.exit(1)

    doc_id = f"doc_{uuid.uuid4()}"
    document = Document(doc_id=doc_id, file_name=doc_name, content=content, structure=structure)
    chunker = Chunker(chunk_rule)
    chunks = chunker.chunk(document)

    processor = LLMProcessor(ve_rule)
    records: List[Dict[str, Any]] = []
    
    # 打印处理信息
    print(f"Starting processing {len(chunks)} chunks with LLM extraction...")

    for i, ch in enumerate(chunks):
        print(f"Processing chunk {i+1}/{len(chunks)}...")
        
        # 使用 LLM 提取元数据
        # 这里的 process 方法会调用 LLM 并根据 output_schema 返回结构化数据
        try:
            extracted = processor.process(ch.text)
        except Exception as e:
            print(f"Error extracting metadata for chunk {ch.chunk_id}: {e}")
            # 降级处理
            extracted = {
                "subject": ch.metadata.get("clean_title") or ch.metadata.get("title", ""),
                "summary": ch.text[:200], # 截取部分作为摘要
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
        milvus.drop_collection(collection_name)
    milvus.get_or_create_collection(collection_name, schema_config=schema_config)
    milvus.save_records(collection_name, records, schema_config=schema_config)

    print(json.dumps({
        "collection": collection_name,
        "chunks": len(chunks),
        "saved_records": len(records)
    }, ensure_ascii=False))

if __name__ == "__main__":
    main()
