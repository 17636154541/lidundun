import os
import sys
import json
from typing import List, Dict, Any

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from core.database import MilvusConnector
from core.llm_processor import LLMProcessor
from models.schemas import VectorEnrichmentRule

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

def answer(question: str, contexts: str) -> str:
    dummy_rule = VectorEnrichmentRule(prompt="", output_schema={"type": "object"}, vectorize_fields=[])
    llm = LLMProcessor(dummy_rule)
    sys_msg = "你是一名面向企业内部制度与业务的助手。仅依据提供的检索片段回答，保持客观、具体、可执行，必要时列出要点。"
    user_msg = f"问题：{question}\n\n检索片段：\n{contexts}\n\n请基于以上片段作答。若信息不足，请明确指出不足之处。"
    messages = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]
    content = llm._call_llm_api(messages, max_tokens=1024)
    return content or ""

def run_query(collection: str, question: str, top_k: int = 5) -> Dict[str, Any]:
    milvus = MilvusConnector()
    results = milvus.search(collection_name=collection, query_text=question, top_k=top_k)
    ctx = build_context(results)
    ans = answer(question, ctx)
    return {"question": question, "top_k": top_k, "results": results, "answer": ans}

def main():
    collection = "aofeishuju_test"
    top_k = 5
    if len(sys.argv) >= 2:
        collection = sys.argv[1]
    if len(sys.argv) >= 3:
        try:
            top_k = int(sys.argv[2])
        except Exception:
            pass

    tests = [
        ("帮我查一下奥飞数据的盈利预测和财务指标，用markdown表格展现。"),
    ]


    outputs: List[Dict[str, Any]] = []
    for q in tests:
        outputs.append(run_query(collection, q, top_k))

    print(json.dumps(outputs, ensure_ascii=False))

if __name__ == "__main__":
    main()

