"""
rule_templates.py

This module provides a library of pre-defined ProcessingRule templates for common,
domain-specific document processing tasks. These templates encapsulate best-practice
configurations for chunking, vector enrichment, and graph enrichment.
"""

# 导入元数据获取模块

from typing import Dict, List, Any, Optional
import json
import logging
from copy import deepcopy

# =================================================================
# 场景：公司制度汇编
# =================================================================
SYSTEM_RULE_V1 = {
    "rule_name": "company_system_compilation",
    "domain": "system",
    "collection_name": "company_system_compilation",
    "recreate_collection": True,

    # 1. 元数据 (此场景下可选)
    "product_metadata": {"domain": "system"},

    # 2. 切片规则
    "chunking_rules": [
        {
            "strategy": "hierarchical_regex",
            "params": {
                "hierarchy_levels": [
                    {"level": 1, "name": "章", "regex": r"^\s*第\s*[一二三四五六七八九十百]+\s*章\s*(.*)"},
                    {"level": 2, "name": "节", "regex": r"^\s*第\s*[一二三四五六七八九十百]+\s*节\s*(.*)"},
                    {"level": 3, "name": "条", "regex": r"^\s*第\s*[一二三四五六七八九十百]+\s*条\s*(.*)"},
                ]
            }
        }
    ],

    # 3. 知识提取
    "knowledge_extraction": {
        "extraction_templates": {
            "default": {
                "prompt": """
            从以下企业内部制度文本中，提取结构化信息以用于向量检索
            - `subject`: 制度主旨（一句话概括该制度的核心目的或适用范围）。
            - `summary`: 对制度内容的详细、客观概括，包括主要规则、流程或要求。
            - `defined_concepts`: 本制度明确定义的专业术语或关键概念列表。例如: ["自营贷款", "资金头寸", "三重一大"]。
            - `involved_roles`: 涉及的组织、岗位或人员角色列表。例如: ["董事会", "风险管理委员会", "高级管理人员", "结算业务部"]。
            - `key_processes_or_actions`: 制度规定的核心流程、操作或管理行为列表。例如: ["召开股东会", "审批贷款", "报送可疑交易", "利率定价"]。
            - `cited_documents`: 本制度引用或依据的其他内部制度、监管规定或外部法规名称列表。例如: ["中信集团'五五三'战略", "《商业银行内部控制指引》"]。
            """,
                "output_schema": {
                    "type": "object",
                    "properties": {
                        "subject": {"type": "string"},
                        "summary": {"type": "string"},
                        "defined_concepts": {"type": "array", "items": {"type": "string"}},
                        "involved_roles": {"type": "array", "items": {"type": "string"}},
                        "key_processes_or_actions": {"type": "array", "items": {"type": "string"}},
                        "cited_documents": {"type": "array", "items": {"type": "string"}}
                    },
                    "required": ["subject", "summary"]
                },
                "vectorize_fields": ["subject", "summary", "involved_roles", "key_processes_or_actions"],
                "vectorization_template": "制度主旨：{subject}\n内容摘要：{summary}\n涉及角色：{involved_roles}\n关键流程与行为：{key_processes_or_actions}"
            }
        }
    }
}




# =================================================================
# 场景：AI发票识别系统
# =================================================================
SYSTEM_RULE_PROMPT = {
    "domain": "",

    # 3. 知识提取
    "knowledge_extraction": {
        "extraction_templates": {
            "default": {
                "prompt": """
            从以下企业内部制度文本中，提取结构化信息以用于向量检索
            - `subject`: 制度主旨（一句话概括该制度的核心目的或适用范围）。
            - `summary`: 对制度内容的详细、客观概括，包括主要规则、流程或要求。
            - `defined_concepts`: 本制度明确定义的专业术语或关键概念列表。例如: ["自营贷款", "资金头寸", "三重一大"]。
            - `involved_roles`: 涉及的组织、岗位或人员角色列表。例如: ["董事会", "风险管理委员会", "高级管理人员", "结算业务部"]。
            - `key_processes_or_actions`: 制度规定的核心流程、操作或管理行为列表。例如: ["召开股东会", "审批贷款", "报送可疑交易", "利率定价"]。
            - `cited_documents`: 本制度引用或依据的其他内部制度、监管规定或外部法规名称列表。例如: ["中信集团'五五三'战略", "《商业银行内部控制指引》"]。
            """,
                "output_schema": {
                    "type": "object",
                    "properties": {
                        "subject": {"type": "string"},
                        "summary": {"type": "string"},
                        "defined_concepts": {"type": "array", "items": {"type": "string"}},
                        "involved_roles": {"type": "array", "items": {"type": "string"}},
                        "key_processes_or_actions": {"type": "array", "items": {"type": "string"}},
                        "cited_documents": {"type": "array", "items": {"type": "string"}}
                    },
                    "required": ["subject", "summary"]
                },
                "vectorize_fields": ["subject", "summary", "involved_roles", "key_processes_or_actions"],
                "vectorization_template": "制度主旨：{subject}\n内容摘要：{summary}\n涉及角色：{involved_roles}\n关键流程与行为：{key_processes_or_actions}"
            }
        }
    }
}







# =================================================================
# 模板注册表 (Template Registry)
# =================================================================
TEMPLATES = {
    "system": SYSTEM_RULE_V1,
}


def get_template(name: str) -> dict:
    """
    Retrieves a processing rule template by its registered name.

    Args:
        name: The name of the template (e.g., 'legal', 'insurance').

    Returns:
        A dictionary containing the processing rule configuration.

    Raises:
        ValueError: If the template name is not found.
    """
    template = TEMPLATES.get(name)
    if not template:
        raise ValueError(f"Template '{name}' not found. Available templates are: {list(TEMPLATES.keys())}")
    return template.copy()  # Return a copy to prevent mutation of the original template


