"""
因子信息融合模块

功能概述：
- 依据入参筛选条件，从 PostgreSQL 表 `t_data_asset_data` 获取满足条件的记录（固定要求 `fct_val_normal = 1`）。
- 以 `(com_name, stock_id, fct_name)` 分组，针对每一组调用大模型将多条 `source_content` 融合为一致的中文描述；出现语义冲突时以发布时间更晚的内容为准。
- 生成指定的 JSON 结构，可直接返回或写入本地文件。

外部依赖：
- 数据库连接复用 `core.save_run_status.get_db_connection`，从 `config.py` 读取 PG 配置。
- 大模型调用复用 `config.py` 的 `LLM_MODEL`、`LLM_API_KEY`、`LLM_BASE_URL`（OpenAI 兼容）。
"""

import os
import sys
import json
from typing import Optional, Dict, Any, List, Tuple
from datetime import datetime
import logging
import psycopg2
import psycopg2.extras
import openai

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CURRENT_DIR)
sys.path.append(ROOT_DIR)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

from config import LLM_MODEL, LLM_API_KEY, LLM_BASE_URL
from core.save_run_status import get_db_connection
import uuid

def _build_filters_sql(filters: Dict[str, Any]) -> Tuple[str, List[Any]]:
    """
    根据入参构建筛选 SQL 与参数列表。

    支持入参：
    - com_name: 公司名称
    - stock_id: 股票代码
    - data_year: 数据年份（字符串或整数）
    - source_release_time_range: 二元数组/元组，形如 ["YYYY-MM-DD", "YYYY-MM-DD"] 或包含时间
    固定条件：fct_val_normal = 1
    """
    clauses: List[str] = []
    params: List[Any] = []
    clauses.append("fct_val_normal = %s")
    params.append("1")
    v = filters.get("com_name")
    if v:
        clauses.append("com_name = %s")
        params.append(v)
    v = filters.get("stock_id")
    if v:
        clauses.append("stock_id = %s")
        params.append(v)
    v = filters.get("data_year")
    if v:
        clauses.append("data_year = %s")
        params.append(str(v))
    rng = filters.get("source_release_time_range")
    if isinstance(rng, (list, tuple)) and len(rng) == 2 and rng[0] and rng[1]:
        clauses.append("source_release_time BETWEEN %s AND %s")
        s = rng[0].strip()
        e = rng[1].strip()
        if len(s) == 10:
            s += " 00:00:00"
        if len(e) == 10:
            e += " 23:59:59"
        params.extend([s, e])
    where_sql = " AND ".join(clauses) if clauses else "1=1"
    # 统一排序，便于时间区间与分组后的统计
    sql = (
        "SELECT * FROM t_data_asset_data WHERE " + where_sql + " ORDER BY com_name, fct_name, source_release_time"
    )
    return sql, params

def _group_by_factor(rows: List[Dict[str, Any]]) -> Dict[Tuple[str, str, str], List[Dict[str, Any]]]:
    """
    以 (com_name, stock_id, fct_name) 进行分组。
    """
    groups: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
    for r in rows:
        key = (str(r.get("com_name", "")), str(r.get("stock_id", "")), str(r.get("fct_name", "")))
        groups.setdefault(key, []).append(r)
    return groups

def _safe_dt(s: Optional[str]) -> Optional[datetime]:
    """
    将 ISO 格式时间字符串安全转换为 datetime；失败返回 None。
    """
    if not s:
        return None
    try:
        return datetime.fromisoformat(s)
    except Exception:
        return None

def _select_latest(rows: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """
    返回发布时间最晚的记录；若均无法解析时间，退回最后一条。
    """
    best = None
    best_dt = None
    for r in rows:
        dt = _safe_dt(r.get("source_release_time"))
        if dt and (best_dt is None or dt > best_dt):
            best = r
            best_dt = dt
    return best or (rows[-1] if rows else None)

def _call_llm_fuse(com_name: str, fct_name: str, year: Optional[str], items: List[Dict[str, Any]]) -> str:
    """
    调用大模型将同一公司同一因子的多条原文融合为一致描述。
    冲突规则：以发布时间更晚的内容为准。
    返回融合后的纯中文文本。
    """
    client = openai.OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)
    parts = []
    for it in items:
        rt = str(it.get("source_release_time", ""))
        ttl = str(it.get("title", "")) if "title" in it else ""
        path = str(it.get("source_content_path", ""))
        content = str(it.get("source_content", ""))
        parts.append(f"发布时间: {rt}\n标题: {ttl}\n路径: {path}\n内容: {content}")
    bundle = "\n\n".join(parts)
    ytext = f"，年份：{year}" if year else ""
    prompt = (
        f"请根据每个因子对应的有效原文 source_content 进行融合：公司：{com_name}，因子：{fct_name}{ytext}。\n"
        f"要求：\n1）对相同含义进行融合输出，避免重复；\n2）出现冲突时以发布时间更晚的内容更新因子值；\n3）最终只输出综合因子值 com_fac_value（一段中文总结文本）。\n\n原文集合：\n{bundle}"
    )
    messages = [
        {"role": "system", "content": "你是数据资产因子融合助手，负责将多个原文片段融合为简洁一致的中文描述。"},
        {"role": "user", "content": prompt}
    ]
    resp = client.chat.completions.create(model=LLM_MODEL, messages=messages, temperature=0.0, max_tokens=2048)
    return resp.choices[0].message.content.strip()
#函数建立构建source_com_fac_content字段
def _build_source_com_fac_content(items: List[Dict[str, Any]]) -> str:
    arr = []
    for it in items:
        obj = {
            "title": str(it.get("title", "")),
            "source_content_path": str(it.get("source_content_path", "")),
            "save_path": str(it.get("save_path", "")),
            "source_release_time": str(it.get("source_release_time", "")),
            "content": str(it.get("source_content", ""))
        }
        arr.append(obj)
    return json.dumps(arr, ensure_ascii=False)
#多表联查t_spider_task_run_result，得到title值和save_path值
def _fetch_titles_for_results(conn, result_ids: List[str]) -> Dict[str, Dict[str, Any]]:
    if not result_ids:
        return {}
    sql = "SELECT result_id, title, save_path FROM t_spider_task_run_result WHERE result_id IN (" + ", ".join(["%s"] * len(result_ids)) + ")"
    cur = conn.cursor(cursor_factory=psycopg2.extras.DictCursor)
    cur.execute(sql, result_ids)
    rows = cur.fetchall()
    m: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        rid = str(r.get("result_id", ""))
        m[rid] = {"title": str(r.get("title", "")), "save_path": str(r.get("save_path", ""))}
    return m

def fuse_factors(filters: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    主流程：按筛选条件获取记录，分组调用大模型融合，返回融合结果列表。

    参数 filters：
    - com_name: 可选，公司名称
    - stock_id: 可选，股票代码
    - data_year: 可选，年份
    - source_release_time_range: 可选，时间区间 [start, end]
    """
    sql, params = _build_filters_sql(filters)
    conn = get_db_connection()
    if not conn:
        raise RuntimeError("database connection failed")
    try:
        # DictCursor 便于以字典访问列
        cur = conn.cursor(cursor_factory=psycopg2.extras.DictCursor)
        cur.execute(sql, params)
        rows_raw = cur.fetchall()
        rows: List[Dict[str, Any]] = []
        for r in rows_raw:
            if isinstance(r, dict):
                rows.append(r)
            else:
                rows.append({k.name if hasattr(k, "name") else k: v for k, v in zip(cur.description, r)})
        #循环传递title和save_path字段
        rids = []
        for r in rows:
            rid = str(r.get("task_result_id", ""))
            if rid:
                rids.append(rid)
        rid_map = _fetch_titles_for_results(conn, list(set(rids)))
        for r in rows:
            rid = str(r.get("task_result_id", ""))
            if rid and rid in rid_map:
                r["title"] = rid_map[rid].get("title", "")
                r["save_path"] = rid_map[rid].get("save_path", "")
        groups = _group_by_factor(rows)
        outputs: List[Dict[str, Any]] = []
        for (com_name, stock_id, fct_name), items in groups.items():
            year = None
            if items:
                year = str(items[0].get("data_year", ""))
            times = [it.get("source_release_time") for it in items if it.get("source_release_time")]
            dt_objs = [d for d in [ _safe_dt(t) for t in times ] if d]
            min_dt = min(dt_objs).isoformat(sep=" ") if dt_objs else ""
            max_dt = max(dt_objs).isoformat(sep=" ") if dt_objs else ""
            #校准最早发布时间和最晚发布时间的值的类型
            rng = filters.get("source_release_time_range")
            if isinstance(rng, (list, tuple)) and len(rng) == 2 and rng[0] and rng[1]:
                s = rng[0].strip()
                e = rng[1].strip()
                if len(s) == 10:
                    s += " 00:00:00"
                if len(e) == 10:
                    e += " 23:59:59"
                min_dt = s
                max_dt = e
            fused_text = _call_llm_fuse(com_name, fct_name, year, items)
            obj = {
                "com_id": str(uuid.uuid4()),
                "fct_name": fct_name,
                "fct_code": "",
                "com_name": com_name,
                "stock_id": stock_id,
                "earliest_release_time": min_dt,
                "latest_release_time": max_dt,
                "source_com_fac_content": _build_source_com_fac_content(items),
                "com_fac_value": fused_text,
                "create_time": datetime.now().isoformat(sep=" "),
                "update_time": datetime.now().isoformat(sep=" ")
            }
            outputs.append(obj)
        return outputs
    finally:
        try:
            conn.close()
        except Exception:
            pass

def fuse_factors_to_json(filters: Dict[str, Any], output_path: Optional[str] = None) -> str:
    """
    执行融合并写入 JSON 文件，返回文件路径。
    """
    result = fuse_factors(filters)
    data = {"factors": result, "count": len(result), "generated_at": datetime.now().isoformat()}
    if not output_path:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(ROOT_DIR, "outputs", f"fused_factors_{ts}.json")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return output_path
