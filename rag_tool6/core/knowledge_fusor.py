import json
import logging
from typing import Dict, Any, List, Tuple, Optional
from models.schemas import ProcessingRule, GlobalEntity, DocumentProcessingResult, ChunkResult
from core.chunker import Chunker, Document
from core.database_operations import DatabaseOperations
from loguru import logger
import uuid
import os
import re
import time
from datetime import datetime

def _resolve_template(template: str, context: Dict) -> str:
    """
    解析模板字符串，替换其中的占位符
    
    Args:
        template: 包含占位符的模板字符串
        context: 用于替换占位符的上下文数据
    
    Returns:
        解析后的字符串
    """
    try:
        return template.format(**context)
    except KeyError as e:
        # 尝试使用默认值
        missing_key = str(e).strip("'")
        context_with_defaults = context.copy()
        context_with_defaults[missing_key] = f"[Missing {missing_key}]"
        return template.format(**context_with_defaults)
    except Exception as e:
        logger.warning(f"Failed to resolve template: {template}, error: {e}")
        return template

def _get_value_from_path(data: Dict, path: str):
    """
    从嵌套字典中根据路径获取值
    
    Args:
        data: 嵌套字典数据
        path: 使用点号分隔的路径，如 "chunk.metadata.extracted_attributes"
    
    Returns:
        找到的值，如果路径不存在则返回None
    """
    if not path or not isinstance(data, dict):
        return None
    
    keys = path.split('.')
    current = data
    
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    
    return current

class KnowledgeFusor:
    """
    知识融合器，负责将提取的数据融合到知识图谱中
    """
    
    def __init__(self, rule: ProcessingRule, db_ops: DatabaseOperations):
        """
        初始化知识融合器
        
        Args:
            rule: 处理规则，包含数据库映射和向量映射
            db_ops: 数据库操作对象
        """
        self.rule = rule
        self.db_ops = db_ops
        self.id_map = {}
        self.fused_nodes_cache = {}
        
    def fuse(self, intermediate_doc: DocumentProcessingResult) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """
        融合处理结果到知识图谱
        
        Args:
            intermediate_doc: 中间处理结果，包含分块和元数据
        
        Returns:
            (graph_data, vector_records): 图数据和向量记录
        """
        doc_meta = intermediate_doc.doc_meta or {}
        all_fused_nodes = {}
        all_fused_edges = []
        vector_records = []
        
        # 处理每个分块
        for chunk in intermediate_doc.chunks:
            chunk_nodes, chunk_edges = self._fuse_chunk(chunk, doc_meta)
            
            # 合并节点和边
            for node in chunk_nodes:
                node_id = node["global_entity_id"]
                if node_id not in all_fused_nodes:
                    all_fused_nodes[node_id] = node
            all_fused_edges.extend(chunk_edges)
            
            # 基于证据生成向量记录（一个证据→一条向量）
            evidence_vectors = self._build_evidence_vector_records(chunk, doc_meta)
            vector_records.extend(evidence_vectors)
        
        graph_data = {"nodes": list(all_fused_nodes.values()), "edges": all_fused_edges}
        logger.info(f"Fusion complete. Produced {len(graph_data['nodes'])} unique nodes, {len(all_fused_edges)} edges, and {len(vector_records)} vector records.")
        
        return graph_data, vector_records
    
    def _fuse_chunk(self, chunk: ChunkResult, doc_meta: Dict) -> Tuple[List[Dict], List[Dict]]:
        """
        融合单个分块，创建节点和边
        
        Args:
            chunk: 分块结果
            doc_meta: 文档元数据
        
        Returns:
            (chunk_nodes, chunk_edges): 分块生成的节点和边
        """
        node_rules = self.rule.db_mapping.node_rules
        edge_rules = self.rule.db_mapping.edge_rules
        
        context_data = {"doc_meta": doc_meta, "chunk": chunk.dict()}
        
        # 获取提取的属性，包含可能的multiple_factors
        extracted_attributes = chunk.metadata.get("extracted_attributes", {})
        context_data["extracted_attributes"] = extracted_attributes
        
        # 初始化节点列表
        chunk_nodes = []
        
        # 创建节点并更新ID映射
        def create_and_map_nodes(node_creator, *args, **kwargs):
            nodes = node_creator(*args, **kwargs)
            for node in nodes:
                # 为每个节点生成规则ID并更新映射
                if node and "global_entity_id" in node:
                    # 确保properties是字典类型
                    if "properties" not in node or not isinstance(node["properties"], dict):
                        node["properties"] = {}
                        logger.warning(f"Node {node.get('global_entity_id')} properties not a dictionary, initializing empty dict")
                    
                    # 构建规则ID以便于边创建时查找
                    if "entity_type" in node and node["entity_type"] == "ListedCompany":
                        # 公司节点特殊处理
                        rule_id = f"company_{node['properties'].get('com_name', 'unknown')}"
                    elif "entity_type" in node and node["entity_type"] == "DataAssetFactor":
                        # 单因子节点
                        rule_id = f"factor_{node['properties'].get('chunk_id', '')}_{node['properties'].get('fct_name', 'unknown')}"
                    elif "entity_type" in node and node["entity_type"] == "Evidence":
                        # 证据节点
                        rule_id = f"evidence_{node['properties'].get('chunk_id', '')}_{node['properties'].get('fct_name', 'unknown')}"
                    elif "entity_type" in node and node["entity_type"] == "MultiTypeDataAssetFactor":
                        # 多类型因子节点
                        rule_id = f"multifactor_{node['properties'].get('chunk_id', '')}_{node['properties'].get('factor_type', 'unknown')}_{node['properties'].get('fct_name', 'unknown')}"
                    elif "entity_type" in node and node["entity_type"] == "MultiTypeEvidence":
                        # 多类型证据节点（去除factor_type拼接）
                        rule_id = f"multievidence_{node['properties'].get('chunk_id', '')}_{node['properties'].get('fct_name', 'unknown')}"
                    else:
                        # 默认规则ID
                        rule_id = node["global_entity_id"]
                    
                    # 更新ID映射
                    self.id_map[rule_id] = node["global_entity_id"]
                    logger.info(f"映射节点ID: {rule_id} -> {node['global_entity_id']}")
            return nodes
        
        # 根据节点规则创建不同类型的节点
        if "create_document_node" in node_rules:
            chunk_nodes.extend(create_and_map_nodes(self._create_document_node, context_data, node_rules["create_document_node"]))
        
        if "create_company_node" in node_rules:
            chunk_nodes.extend(create_and_map_nodes(self._create_company_node, context_data, node_rules["create_company_node"]))
        
        # 检查是否有多个因子需要处理
        if extracted_attributes and "multiple_factors" in extracted_attributes and extracted_attributes["multiple_factors"]:
            chunk_nodes.extend(create_and_map_nodes(self._create_multi_factor_nodes, context_data, extracted_attributes["multiple_factors"], node_rules))
        else:
            # 如果没有multiple_factors，尝试创建单因子节点
            chunk_nodes.extend(create_and_map_nodes(self._create_single_factor_nodes, context_data, node_rules))
        
        # 构建边
        chunk_edges = self._build_chunk_edges(context_data, edge_rules)
        
        logger.info(f"分块 {chunk.chunk_id} 融合完成，创建了 {len(chunk_nodes)} 个节点和 {len(chunk_edges)} 条边")
        return chunk_nodes, chunk_edges
    
    def _create_node_from_rule(self, context_data: Dict, rule_def: Dict, item: Optional[Dict] = None) -> Optional[Dict]:
        """
        根据规则创建单个节点
        
        Args:
            context_data: 包含文档元数据、分块信息、提取属性等的上下文
            rule_def: 节点规则定义
            item: 可选参数，用于处理多因子数据时的单个因子项
            
        Returns:
            创建的融合节点对象，包含global_entity_id、entity_type和properties，若创建失败则返回None
        """
        try:
            # 创建格式化上下文
            format_context = {
                "item": item,
                **context_data.get("doc_meta", {}),
                **context_data.get("chunk", {}),
                **context_data.get("extracted_attributes", {})
            }
            
            # 如果item是字典，将其内容添加到格式化上下文中
            if isinstance(item, dict):
                format_context.update(item)
                # 确保factor_type存在并有默认值
                if "factor_type" not in format_context:
                    format_context["factor_type"] = "unknown"
            
            # 创建基于规则的ID
            try:
                rule_id = rule_def["id_template"].format(**format_context)
            except KeyError as e:
                missing_key = str(e).strip("'")
                # 为缺失的键提供默认值
                format_context[missing_key] = f"default_{missing_key}"
                rule_id = rule_def["id_template"].format(**format_context)
                logger.warning(f"Missing key '{missing_key}' in template, using default value for rule_id")
            except Exception as e:
                # 处理其他格式化错误
                logger.error(f"Failed to format rule_id: {str(e)}")
                rule_id = f"node_{str(uuid.uuid4())[:8]}"
                logger.warning(f"Using fallback rule_id: {rule_id}")
            
            # 构建属性
            props = {}
            
            # 创建更全面的属性上下文
            prop_context = {
                "item": item,
                **context_data.get("doc_meta", {}),
                **context_data.get("chunk", {})
            }
            
            # 优先从extracted_attributes获取数据
            extracted_attrs = context_data.get("extracted_attributes", {})
            prop_context.update(extracted_attrs)
            
            # 特殊处理chunk中的metadata.extracted_attributes
            chunk_data = context_data.get("chunk", {})
            if isinstance(chunk_data, dict):
                chunk_metadata = chunk_data.get("metadata", {})
                if isinstance(chunk_metadata, dict):
                    chunk_extracted_attrs = chunk_metadata.get("extracted_attributes", {})
                    if isinstance(chunk_extracted_attrs, dict):
                        prop_context.update(chunk_extracted_attrs)
            
            # 确保item的字段也被包含在prop_context中
            if isinstance(item, dict):
                prop_context.update(item)
            
            # 处理属性映射
            if "properties_map" in rule_def:
                for prop_name, prop_template in rule_def["properties_map"].items():
                    try:
                        prop_value = prop_template.format(**prop_context)
                        if prop_value is not None:
                            props[prop_name] = prop_value
                        else:
                            props[prop_name] = ""
                    except KeyError as e:
                        missing_key = str(e).strip("'")
                        logger.warning(f"Could not resolve property '{prop_name}' from template '{prop_template}'. Missing key: {missing_key}")
                        
                        # 尝试直接从各个数据源获取缺失的键
                        if missing_key in prop_context and prop_context[missing_key] is not None:
                            props[prop_name] = prop_context[missing_key]
                        elif missing_key in extracted_attrs and extracted_attrs[missing_key] is not None:
                            props[prop_name] = extracted_attrs[missing_key]
                        elif isinstance(item, dict) and missing_key in item and item[missing_key] is not None:
                            props[prop_name] = item[missing_key]
                        else:
                            # 设置有意义的默认值
                            props[prop_name] = f"[Missing {missing_key}]"
                    except Exception as e:
                        logger.error(f"Error processing property '{prop_name}': {str(e)}")
                        props[prop_name] = f"[Error processing {prop_name}]"
            
            # 确保props是字典且不包含None值
            for key, value in list(props.items()):
                if value is None:
                    props[key] = ""
            
            # 增强source_content字段提取逻辑
            if "source_content" not in props or not props["source_content"]:
                source_content = extracted_attrs.get("source_content", "")
                if not source_content and isinstance(item, dict):
                    source_content = item.get("source_content", "")
                if not source_content and "factor_data" in context_data:
                    source_content = context_data["factor_data"].get("source_content", "")
                if not source_content:
                    source_content = chunk_data.get("content", "")
                props["source_content"] = source_content
                logger.info(f"提取source_content成功: 长度={len(source_content)}字符")
            
            # 确保chunk_id始终存在于properties中
            if "chunk_id" not in props and chunk_data.get("chunk_id"):
                props["chunk_id"] = chunk_data["chunk_id"]
            
            # 获取实体类型
            entity_type = rule_def.get("entity_type", "default")
            
            # 检查节点是否可融合
            is_mergeable = rule_def.get("mergeable", False)
            
            if is_mergeable:
                # 可融合节点：使用_get_or_create_global_entity
                node_name = props.get("com_name", props.get("name", rule_id))
                logger.info(f"Creating mergeable node: {node_name} with type {entity_type}")
                return self._get_or_create_global_entity(entity_type, node_name, props, rule_def)
            else:
                # 不可融合节点：使用_create_non_global_entity
                # 提取公司约束信息，确保公司隔离原则
                company_constraint = None
                if entity_type in ["DataAssetFactor", "MultiTypeDataAssetFactor", "Evidence", "MultiTypeEvidence"]:
                    # 对于因子和证据节点，确保公司隔离
                    company_constraint = props.get("com_name", "unknown_company")
                    logger.info(f"Applying company constraint for {entity_type}: {company_constraint}")
                
                logger.info(f"Creating non-mergeable node: {rule_id} with type {entity_type}")
                node = self._create_non_global_entity(entity_type, props, company_constraint)
                
                # 立即映射确保后续边创建能找到节点
                if node and "global_entity_id" in node:
                    # 根据实体类型生成更准确的规则ID
                    if entity_type == "ListedCompany":
                        map_rule_id = f"company_{props.get('com_name', 'unknown')}"
                    elif entity_type == "DataAssetFactor":
                        map_rule_id = f"factor_{props.get('chunk_id', '')}_{props.get('fct_name', 'unknown')}"
                    elif entity_type == "Evidence":
                        map_rule_id = f"evidence_{props.get('chunk_id', '')}_{props.get('fct_name', 'unknown')}"
                    elif entity_type == "MultiTypeDataAssetFactor":
                        map_rule_id = f"multifactor_{props.get('chunk_id', '')}_{props.get('factor_type', 'unknown')}_{props.get('fct_name', 'unknown')}"
                    elif entity_type == "MultiTypeEvidence":
                        map_rule_id = f"multievidence_{props.get('chunk_id', '')}_{props.get('fct_name', 'unknown')}"
                    else:
                        map_rule_id = rule_id
                    
                    # 更新ID映射
                    self.id_map[map_rule_id] = node["global_entity_id"]
                    logger.info(f"Immediate mapping: {map_rule_id} -> {node['global_entity_id']}")
                
                return node
        
        except Exception as e:
            logger.error(f"Error creating node from rule {rule_def.get('id_template', 'unknown')}: {str(e)}")
            # 在异常情况下返回一个基本节点，确保流程不会中断
            fallback_node = {
                "global_entity_id": f"error_node_{str(uuid.uuid4())[:8]}",
                "entity_type": "ErrorNode",
                "properties": {"error_message": str(e)}
            }
            return fallback_node

    # ========== 专门的可融合节点创建函数 ==========
    
    def create_company_node(self, company_name: str, stock_code: str = None, additional_properties: Dict = None) -> Dict:
        """
        创建公司节点（可融合）
        
        Args:
            company_name: 公司名称
            stock_code: 股票代码
            additional_properties: 额外的属性
            
        Returns:
            融合后的公司节点
        """
        properties = {
            "com_name": company_name,
            "entity_type": "ListedCompany"
        }
        
        if stock_code:
            properties["stock_code"] = stock_code
            
        if additional_properties:
            properties.update(additional_properties)
            
        # 使用可融合节点创建逻辑
        return self._get_or_create_global_entity("ListedCompany", company_name, properties)
    
    def create_factor_node(self, factor_name: str, company_name: str, factor_code: str = None, 
                          year: str = None, chunk_id: str = None, source_content: str = None,
                          additional_properties: Dict = None) -> Dict:
        """
        创建因子节点（可融合）
        基于属性组合(fct_name, com_name, fct_code, year)进行匹配
        
        Args:
            factor_name: 因子名称
            company_name: 公司名称
            factor_code: 因子代码
            year: 年份
            chunk_id: 分块ID
            source_content: 源内容
            additional_properties: 额外的属性
            
        Returns:
            融合后的因子节点
        """
        properties = {
            "fct_name": factor_name,
            "com_name": company_name,
            "entity_type": "DataAssetFactor"
        }
        
        if factor_code:
            properties["fct_code"] = factor_code
            
        if year:
            properties["year"] = year
            
        if chunk_id:
            properties["chunk_id"] = chunk_id
            
        if source_content:
            properties["source_content"] = source_content
            
        if additional_properties:
            properties.update(additional_properties)
            
        # 使用可融合节点创建逻辑
        return self._get_or_create_global_entity("DataAssetFactor", factor_name, properties)
    
    def create_multi_factor_node(self, factor_name: str, company_name: str, factor_type: str,
                                factor_code: str = None, year: str = None, chunk_id: str = None,
                                source_content: str = None, additional_properties: Dict = None) -> Dict:
        """
        创建多类型因子节点（可融合）
        基于属性组合(fct_name, com_name, fct_code, year, factor_type)进行匹配
        
        Args:
            factor_name: 因子名称
            company_name: 公司名称
            factor_type: 因子类型
            factor_code: 因子代码
            year: 年份
            chunk_id: 分块ID
            source_content: 源内容
            additional_properties: 额外的属性
            
        Returns:
            融合后的多类型因子节点
        """
        properties = {
            "fct_name": factor_name,
            "com_name": company_name,
            "factor_type": factor_type,
            "entity_type": "MultiTypeDataAssetFactor"
        }
        
        if factor_code:
            properties["fct_code"] = factor_code
            
        if year:
            properties["year"] = year
            
        if chunk_id:
            properties["chunk_id"] = chunk_id
            
        if source_content:
            properties["source_content"] = source_content
            
        if additional_properties:
            properties.update(additional_properties)
            
        # 使用可融合节点创建逻辑
        return self._get_or_create_global_entity("MultiTypeDataAssetFactor", factor_name, properties)
    
    # ========== 专门的不可融合节点创建函数 ==========
    
    def create_evidence_node(self, factor_name: str, company_name: str, chunk_id: str = None,
                           source_content: str = None, additional_properties: Dict = None) -> Dict:
        """
        创建证据节点（不可融合）
        
        Args:
            factor_name: 因子名称
            company_name: 公司名称
            chunk_id: 分块ID
            source_content: 源内容
            additional_properties: 额外的属性
            
        Returns:
            新的证据节点（不可融合）
        """
        properties = {
            "fct_name": factor_name,
            "com_name": company_name,
            "entity_type": "Evidence"
        }
        
        if chunk_id:
            properties["chunk_id"] = chunk_id
            
        if source_content:
            properties["source_content"] = source_content
            
        if additional_properties:
            properties.update(additional_properties)
            
        # 确保公司隔离原则
        company_constraint = company_name
        
        # 使用不可融合节点创建逻辑
        return self._create_non_global_entity("Evidence", properties, company_constraint)
    
    def create_multi_evidence_node(self, factor_name: str, company_name: str, factor_type: str,
                                  chunk_id: str = None, source_content: str = None,
                                  additional_properties: Dict = None) -> Dict:
        """
        创建多类型证据节点（不可融合）
        
        Args:
            factor_name: 因子名称
            company_name: 公司名称
            factor_type: 因子类型
            chunk_id: 分块ID
            source_content: 源内容
            additional_properties: 额外的属性
            
        Returns:
            新的多类型证据节点（不可融合）
        """
        properties = {
            "fct_name": factor_name,
            "com_name": company_name,
            "factor_type": factor_type,
            "entity_type": "MultiTypeEvidence"
        }
        
        if chunk_id:
            properties["chunk_id"] = chunk_id
            
        if source_content:
            properties["source_content"] = source_content
            
        if additional_properties:
            properties.update(additional_properties)
            
        # 确保公司隔离原则
        company_constraint = company_name
        
        # 使用不可融合节点创建逻辑
        return self._create_non_global_entity("MultiTypeEvidence", properties, company_constraint)
    
    def _create_company_node(self, context_data: Dict, rule_def: Dict) -> List[Dict]:
        """
        创建公司节点
        """
        nodes = []
        node = self._create_node_from_rule(context_data, rule_def)
        if node:
            nodes.append(node)
        return nodes
    
    def _create_single_factor_nodes(self, context_data: Dict, node_rules: Dict) -> List[Dict]:
        """
        创建单因子节点
        """
        nodes = []
        if "create_factor_node" in node_rules:
            node = self._create_node_from_rule(context_data, node_rules["create_factor_node"])
            if node:
                nodes.append(node)
        return nodes
    
    def _create_multi_factor_nodes(self, context_data: Dict, multiple_factors: List[Dict], node_rules: Dict) -> List[Dict]:
        """
        创建多因子节点和对应的多证据节点
        """
        nodes = []
        
        # 遍历每个因子
        for factor in multiple_factors:
            # 确保factor_type存在
            factor_type = factor.get("factor_type", "unknown")
            factor["factor_type"] = factor_type
            
            # 创建多类型因子节点
            if "create_multi_factor_node" in node_rules:
                # 为每个因子创建特定的上下文，使用新的映射字段
                factor_context = context_data.copy()
                # 确保上下文中包含所有必要的映射字段
                mapped_factor = {
                    "factor_type": factor_type,
                    "fct_name": factor.get("fct_name", ""),
                    "reason_for_evidence": factor.get("reason_for_evidence", ""),
                    "fct_val_normal": factor.get("fct_val_normal", ""),
                    "source_content": factor.get("source_content", ""),
                    "chunk_id": context_data.get("chunk", {}).get("chunk_id", "")
                }
                factor_context.update(mapped_factor)
                
                # 使用映射后的因子作为item创建节点
                node = self._create_node_from_rule(factor_context, node_rules["create_multi_factor_node"], mapped_factor)
                if node:
                    nodes.append(node)
                else:
                    logger.warning(f"Failed to create multi-factor node for factor type: {factor_type}")
            
            # 创建多类型证据节点
            if "create_multi_evidence_node" in node_rules:
                # 为每个因子创建特定的上下文，使用新的映射字段
                factor_context = context_data.copy()
                # 确保上下文中包含所有必要的映射字段，包括元数据
                mapped_factor = {
                    "factor_type": factor_type,
                    "fct_name": factor.get("fct_name", ""),
                    "reason_for_evidence": factor.get("reason_for_evidence", ""),
                    "fct_val_normal": factor.get("fct_val_normal", ""),
                    "source_content": factor.get("source_content", ""),
                    "chunk_id": context_data.get("chunk", {}).get("chunk_id", ""),
                    "title": context_data.get("doc_meta", {}).get("title", ""),
                    "detail_url": context_data.get("doc_meta", {}).get("detail_url", ""),
                    "release_time": context_data.get("doc_meta", {}).get("release_time", ""),
                    "com_name": context_data.get("doc_meta", {}).get("com_name", ""),
                    "stock_code": context_data.get("doc_meta", {}).get("stock_code", "")
                }
                factor_context.update(mapped_factor)
                
                # 使用映射后的因子作为item创建节点
                node = self._create_node_from_rule(factor_context, node_rules["create_multi_evidence_node"], mapped_factor)
                if node:
                    nodes.append(node)
                else:
                    logger.warning(f"Failed to create multi-evidence node for factor type: {factor_type}")
        
        logger.info(f"Created {len(nodes)} nodes from multiple factors")
        return nodes
    
    def _build_chunk_edges(self, context_data: Dict, edge_rules: Dict) -> List[Dict]:
        """
        根据边规则构建分块的边
        
        Args:
            context_data: 上下文数据
            edge_rules: 边规则配置
        
        Returns:
            边列表
        """
        edges = []
        
        # 处理传统单因子关系
        if "link_company_to_factor" in edge_rules and "link_factor_to_evidence" in edge_rules:
            edges.extend(self._build_company_factor_evidence_edges(context_data, edge_rules))
        
        # 处理多类型因子关系（如果存在）
        extracted_attributes = context_data.get("extracted_attributes", {})
        multiple_factors = extracted_attributes.get("multiple_factors", [])
        
        if multiple_factors and "link_company_to_multifactor" in edge_rules and "link_multifactor_to_multievidence" in edge_rules:
            # 为每个多类型因子构建公司-因子关系和因子-证据关系
            for factor_data in multiple_factors:
                if factor_data:
                    # 构建公司-多类型因子关系
                    edges.extend(self._build_company_multifactor_edge(
                        context_data, 
                        factor_data, 
                        edge_rules["link_company_to_multifactor"]
                    ))
                    
                    # 构建多类型因子-多类型证据关系
                    edges.extend(self._build_multifactor_multievidence_edge(
                        context_data, 
                        factor_data, 
                        edge_rules["link_multifactor_to_multievidence"]
                    ))
        
        # 记录构建的边数量
        logger.info(f"构建了 {len(edges)} 条边")
        return edges
    
    def _build_company_multifactor_edge(self, context_data: Dict, factor_data: Dict, edge_rule: Dict) -> List[Dict]:
        """
        构建公司到多类型因子的边
        
        Args:
            context_data: 上下文数据
            factor_data: 多类型因子数据
            edge_rule: 边规则
        
        Returns:
            边列表
        """
        edges = []
        
        # 获取文档元数据中的公司信息
        doc_meta = context_data.get("doc_meta", {})
        com_name = doc_meta.get("com_name", "")
        
        # 获取因子信息
        fct_name = factor_data.get("fct_name", "")
        factor_type = factor_data.get("factor_type", "")
        chunk_id = context_data.get("chunk", {}).get("chunk_id", "")
        
        if not com_name or not fct_name or not factor_type:
            logger.warning(f"缺少构建公司-多类型因子边的必要信息: com_name={com_name}, fct_name={fct_name}, factor_type={factor_type}")
            return edges
        
        # 构建规则ID以查找节点
        company_rule_id = f"company_{com_name}"
        factor_rule_id = f"multifactor_{chunk_id}_{factor_type}_{fct_name}"
        
        # 尝试多种公司规则ID格式查找节点
        company_rule_ids = [
            company_rule_id,
            f"globalentity_{com_name}",
            f"listedcompany_{com_name}"
        ]
        
        company_id = None
        for rule_id in company_rule_ids:
            company_id = self.id_map.get(rule_id)
            if company_id:
                logger.info(f"使用规则ID {rule_id} 找到公司节点")
                break
        
        factor_id = self.id_map.get(factor_rule_id)
        
        if not company_id:
            logger.warning(f"找不到公司节点ID，尝试了规则ID: {company_rule_ids}")
        if not factor_id:
            logger.warning(f"找不到多类型因子节点ID: {factor_rule_id}")
        
        if company_id and factor_id:
            # 创建边属性
            edge_props = {
                "fct_name": fct_name,
                "chunk_id": chunk_id,
                "factor_type": factor_type,
                "created_at": datetime.now().isoformat()
            }
            
            edge = {
                "source_node_id": company_id,
                "target_node_id": factor_id,
                "relationship_type": edge_rule.get("relationship_type", "HAS_MULTI_FACTOR"),
                "properties": edge_props
            }
            
            edges.append(edge)
            logger.info(f"创建公司-多类型因子边: 公司ID={company_id}, 因子ID={factor_id}, 因子类型={factor_type}")
        
        return edges
    
    def _build_multifactor_multievidence_edge(self, context_data: Dict, factor_data: Dict, edge_rule: Dict) -> List[Dict]:
        """
        构建多类型因子到多类型证据的边
        
        Args:
            context_data: 上下文数据
            factor_data: 多类型因子数据
            edge_rule: 边规则
        
        Returns:
            边列表
        """
        edges = []
        
        # 获取因子信息
        fct_name = factor_data.get("fct_name", "")
        factor_type = factor_data.get("factor_type", "")
        chunk_id = context_data.get("chunk", {}).get("chunk_id", "")
        
        # 获取证据信息
        evidence_info = factor_data.get("evidence", {})
        reason_for_evidence = evidence_info.get("reason_for_evidence", "")
        
        if not fct_name or not factor_type:
            logger.warning(f"缺少构建多类型因子-证据边的必要信息: fct_name={fct_name}, factor_type={factor_type}")
            return edges
        
        # 构建规则ID以查找节点
        factor_rule_id = f"multifactor_{chunk_id}_{factor_type}_{fct_name}"
        evidence_rule_id = f"multievidence_{chunk_id}_{fct_name}"
        
        # 查找节点ID
        factor_id = self.id_map.get(factor_rule_id)
        evidence_id = self.id_map.get(evidence_rule_id)
        
        if not factor_id:
            logger.warning(f"找不到多类型因子节点ID: {factor_rule_id}")
        if not evidence_id:
            logger.warning(f"找不到多类型证据节点ID: {evidence_rule_id}")
        
        if factor_id and evidence_id:
            # 创建边属性
            edge_props = {
                "fct_name": fct_name,
                "chunk_id": chunk_id,
                "factor_type": factor_type,
                "reason_for_evidence": reason_for_evidence,
                "created_at": datetime.now().isoformat()
            }
            
            edge = {
                "source_node_id": factor_id,
                "target_node_id": evidence_id,
                "relationship_type": edge_rule.get("relationship_type", "HAS_MULTI_EVIDENCE"),
                "properties": edge_props
            }
            
            edges.append(edge)
            logger.info(f"创建多类型因子-证据边: 因子ID={factor_id}, 证据ID={evidence_id}, 因子类型={factor_type}")
        
        return edges
        
    def _build_company_factor_evidence_edges(self, context_data: Dict, edge_rules: Dict) -> List[Dict]:
        """
        构建公司-因子-证据关系
        """
        edges = []
        
        # 获取文档元数据中的公司信息
        doc_meta = context_data.get("doc_meta", {})
        com_name = doc_meta.get("com_name", "")
        
        # 获取分块和提取属性信息
        chunk = context_data.get("chunk", {})
        chunk_id = chunk.get("chunk_id", "")
        extracted_attributes = context_data.get("extracted_attributes", {})
        
        # 获取因子信息
        fct_name = extracted_attributes.get("fct_name", "")
        
        if not com_name or not chunk_id or not fct_name:
            logger.warning(f"缺少构建公司-因子-证据边的必要信息: com_name={com_name}, chunk_id={chunk_id}, fct_name={fct_name}")
            return edges
        
        # 构建规则ID以查找节点
        company_rule_id = f"company_{com_name}"
        factor_rule_id = f"factor_{chunk_id}_{fct_name}"
        evidence_rule_id = f"evidence_{chunk_id}_{fct_name}"
        
        # 尝试多种公司规则ID格式查找节点
        company_rule_ids = [
            company_rule_id,
            f"globalentity_{com_name}",
            f"listedcompany_{com_name}"
        ]
        
        company_id = None
        for rule_id in company_rule_ids:
            company_id = self.id_map.get(rule_id)
            if company_id:
                logger.info(f"使用规则ID {rule_id} 找到公司节点")
                break
        
        factor_id = self.id_map.get(factor_rule_id)
        evidence_id = self.id_map.get(evidence_rule_id)
        
        if not company_id:
            logger.warning(f"找不到公司节点ID，尝试了规则ID: {company_rule_ids}")
        if not factor_id:
            logger.warning(f"找不到因子节点ID: {factor_rule_id}")
        if not evidence_id:
            logger.warning(f"找不到证据节点ID: {evidence_rule_id}")
        
        # 创建公司到因子的边
        if company_id and factor_id:
            # 从边规则获取关系类型
            company_factor_rel_type = edge_rules.get("link_company_to_factor", {}).get("relationship_type", "HAS_FACTOR")
            
            edge_props = {
                "fct_name": fct_name,
                "chunk_id": chunk_id,
                "created_at": datetime.now().isoformat()
            }
            
            edge = {
                "source_node_id": company_id,
                "target_node_id": factor_id,
                "relationship_type": company_factor_rel_type,
                "properties": edge_props
            }
            
            edges.append(edge)
            logger.info(f"创建公司-因子边: 公司ID={company_id}, 因子ID={factor_id}")
        
        # 创建因子到证据的边
        if factor_id and evidence_id:
            # 从边规则获取关系类型
            factor_evidence_rel_type = edge_rules.get("link_factor_to_evidence", {}).get("relationship_type", "HAS_EVIDENCE")
            
            # 获取证据理由
            reason_for_evidence = extracted_attributes.get("reason_for_evidence", "")
            
            edge_props = {
                "fct_name": fct_name,
                "chunk_id": chunk_id,
                "reason_for_evidence": reason_for_evidence,
                "created_at": datetime.now().isoformat()
            }
            
            edge = {
                "source_node_id": factor_id,
                "target_node_id": evidence_id,
                "relationship_type": factor_evidence_rel_type,
                "properties": edge_props
            }
            
            edges.append(edge)
            logger.info(f"创建因子-证据边: 因子ID={factor_id}, 证据ID={evidence_id}")
        
        return edges

    def _get_or_create_global_entity(self, entity_type: str, entity_name: str, properties: Dict, rule_def: Dict = None) -> Optional[Dict]:
        """
        获取或创建全局实体，支持基于属性的匹配和融合
        
        融合约束细则实现：
        - 公司节点融合：严格使用(com_name, stock_code)组合作为唯一融合键
        - 因子节点融合：使用(fct_name, com_name, fct_code, year)四元组作为融合键
        - 多类型因子节点融合：同样使用(fct_name, com_name, fct_code, year)四元组作为融合键
        
        只有当所有融合键字段值完全一致时才执行融合，否则保留原节点并创建新节点。
        
        Args:
            entity_type: 实体类型（ListedCompany, DataAssetFactor, MultiTypeDataAssetFactor等）
            entity_name: 实体名称
            properties: 实体属性
            rule_def: 节点规则定义，包含merge_keys信息
            
        Returns:
            融合后的节点对象，包含global_entity_id、entity_type和融合后的properties
        """
        fusion_start_time = datetime.now()
        fusion_operation = "CREATE_NEW"  # 记录融合操作类型：CREATE_NEW 或 MERGE_EXISTING
        
        try:
            # 获取融合键配置，严格按照约束细则
            merge_keys = self._get_merge_keys_by_entity_type(entity_type, rule_def)
            
            # 记录融合键信息用于日志
            logger.info(f"🔍 融合键提取 - 实体类型: {entity_type}, 融合键: {merge_keys}")
            logger.info(f"📋 属性内容检查 - 属性键: {list(properties.keys())}")
            
            # 验证所有融合键字段是否都存在于属性中
            missing_keys = []
            for key in merge_keys:
                if key not in properties or properties[key] is None:
                    missing_keys.append(key)
            
            if missing_keys:
                logger.warning(f"⚠️ 融合键字段缺失 - 缺失字段: {missing_keys}, 创建新节点")
                fusion_operation = "CREATE_NEW_MISSING_KEYS"
                return self._create_new_entity_with_missing_keys(entity_type, properties, fusion_start_time, missing_keys)
            
            # 构建精确的融合键组合
            merge_values = []
            merge_values_str = []
            for key in merge_keys:
                value = properties.get(key, "")
                merge_values.append(value)
                merge_values_str.append(str(value))
            
            merge_key = f"{entity_type}:{'|'.join(merge_values_str)}"
            
            # 详细记录融合键构建过程
            logger.info(f"🔑 融合键构建 - 完整键: {merge_key}")
            logger.info(f"🔑 融合键字段值: {dict(zip(merge_keys, merge_values))}")
            
            # 首先检查内存缓存中是否已存在完全相同的实体
            if merge_key in self.fused_nodes_cache:
                existing_node_id = self.fused_nodes_cache[merge_key]
                fusion_operation = "FOUND_IN_CACHE"
                
                # 详细记录缓存命中情况
                logger.info(f"✅ 缓存命中 - 融合键: {merge_key}, 节点ID: {existing_node_id}")
                logger.info(f"🔄 缓存融合决策 - 跳过数据库搜索，直接返回缓存节点")
                
                return {
                    "global_entity_id": existing_node_id,
                    "entity_type": entity_type,
                    "properties": properties,
                    "fusion_info": {
                        "operation": fusion_operation,
                        "merge_key": merge_key,
                        "merge_keys": merge_keys,
                        "merge_values": merge_values,
                        "fusion_time": fusion_start_time.isoformat(),
                        "source": "cache"
                    }
                }
            
            # 在数据库中查找完全匹配的现有实体
            try:
                # 构建精确匹配查询条件
                merge_conditions = {}
                for key in merge_keys:
                    merge_conditions[key] = properties.get(key)
                
                logger.info(f"🔍 数据库搜索开始 - 实体类型: {entity_type}")
                logger.info(f"🔍 搜索条件: {merge_conditions}")
                
                existing_entities = self.db_ops.search_global_entities_by_conditions(entity_type, merge_conditions)
                
                logger.info(f"🔍 数据库搜索结果 - 找到 {len(existing_entities)} 个匹配的实体")
                
                if existing_entities:
                    # 找到完全匹配的实体，执行融合操作
                    existing_entity = existing_entities[0]
                    entity_id = existing_entity["global_entity_id"]
                    fusion_operation = "MERGE_EXISTING"
                    
                    # 更新内存缓存
                    self.fused_nodes_cache[merge_key] = entity_id
                    self.id_map[merge_key] = entity_id
                    
                    # 记录融合操作的详细信息
                    fusion_end_time = datetime.now()
                    fusion_duration = (fusion_end_time - fusion_start_time).total_seconds() * 1000
                    
                    logger.info(f"✅ 融合成功 - 从数据库找到匹配实体")
                    logger.info(f"📊 融合统计 - 原节点ID: {entity_id}")
                    logger.info(f"📊 融合统计 - 融合键: {merge_key}")
                    logger.info(f"📊 融合统计 - 操作类型: {fusion_operation}")
                    logger.info(f"📊 融合统计 - 耗时: {fusion_duration:.2f}ms")
                    logger.info(f"📊 融合统计 - 时间戳: {fusion_start_time.isoformat()}")
                    
                    return {
                        "global_entity_id": entity_id,
                        "entity_type": entity_type,
                        "properties": properties,
                        "fusion_info": {
                            "operation": fusion_operation,
                            "merge_key": merge_key,
                            "merge_keys": merge_keys,
                            "merge_values": merge_values,
                            "original_entity": existing_entity,
                            "fusion_time": fusion_start_time.isoformat(),
                            "fusion_duration_ms": fusion_duration,
                            "source": "database"
                        }
                    }
                    
            except Exception as db_error:
                logger.error(f"❌ 数据库搜索失败 - 融合键: {merge_key}, 错误: {str(db_error)}")
                fusion_operation = "DATABASE_SEARCH_FAILED"
            
            # 如果数据库中不存在完全匹配的实体，创建新的全局实体
            fusion_operation = "CREATE_NEW"
            new_entity_id = str(uuid.uuid4())
            
            # 🛠️ 实际保存到Neo4j数据库
            try:
                # 创建GlobalEntity模型实例
                global_entity = GlobalEntity(
                    global_entity_id=new_entity_id,
                    entity_type=entity_type,
                    domain=self.rule.domain,
                    canonical_name=entity_name,
                    aliases=[],
                    properties=properties.copy()
                )
                
                # 调用Neo4j连接器保存到数据库
                saved_entity = self.db_ops.neo4j.create_global_entity(global_entity)
                
                logger.info(f"💾 实体已成功保存到Neo4j - 节点ID: {new_entity_id}")
                
            except Exception as save_error:
                logger.error(f"❌ 保存新实体到Neo4j失败 - 错误: {str(save_error)}")
                # 即使保存失败，也继续返回实体信息（用于内存操作）
                fusion_operation = "CREATE_NEW_SAVE_FAILED"
            
            # 更新缓存和映射
            self.fused_nodes_cache[merge_key] = new_entity_id
            self.id_map[merge_key] = new_entity_id
            
            # 记录新实体创建的详细信息
            fusion_end_time = datetime.now()
            fusion_duration = (fusion_end_time - fusion_start_time).total_seconds() * 1000
            
            logger.info(f"🆕 创建新实体 - 实体类型: {entity_type}")
            logger.info(f"📊 创建统计 - 新节点ID: {new_entity_id}")
            logger.info(f"📊 创建统计 - 融合键: {merge_key}")
            logger.info(f"📊 创建统计 - 耗时: {fusion_duration:.2f}ms")
            logger.info(f"📊 创建统计 - 时间戳: {fusion_start_time.isoformat()}")
            
            return {
                "global_entity_id": new_entity_id,
                "entity_type": entity_type,
                "properties": properties,
                "fusion_info": {
                    "operation": fusion_operation,
                    "merge_key": merge_key,
                    "merge_keys": merge_keys,
                    "merge_values": merge_values,
                    "fusion_time": fusion_start_time.isoformat(),
                    "fusion_duration_ms": fusion_duration,
                    "source": "new_creation"
                }
            }
            
        except Exception as e:
            fusion_operation = "ERROR"
            fusion_end_time = datetime.now()
            fusion_duration = (fusion_end_time - fusion_start_time).total_seconds() * 1000
            
            logger.error(f"❌ 融合过程发生错误 - 实体类型: {entity_type}, 融合键: {merge_key if 'merge_key' in locals() else 'N/A'}")
            logger.error(f"❌ 错误详情 - 操作: {fusion_operation}, 耗时: {fusion_duration:.2f}ms")
            logger.error(f"❌ 错误堆栈: {str(e)}")
            
            # 在错误情况下返回一个基本节点
            error_node_id = f"error_global_{str(uuid.uuid4())[:8]}"
            return {
                "global_entity_id": error_node_id,
                "entity_type": entity_type,
                "properties": properties,
                "fusion_info": {
                    "operation": fusion_operation,
                    "error": str(e),
                    "fusion_time": fusion_start_time.isoformat(),
                    "fusion_duration_ms": fusion_duration
                }
            }

    def _get_merge_keys_by_entity_type(self, entity_type: str, rule_def: Dict = None) -> List[str]:
        """
        根据实体类型获取对应的融合键配置
        
        严格按照融合约束细则：
        - 公司节点：ListedCompany -> ["com_name", "stock_code"]
        - 因子节点：DataAssetFactor -> ["fct_name", "com_name", "fct_code", "year"]
        - 多类型因子节点：MultiTypeDataAssetFactor -> ["fct_name", "com_name", "fct_code", "year"]
        """
        # 首先尝试从规则定义中获取融合键
        if rule_def and "merge_keys" in rule_def and rule_def["merge_keys"]:
            return rule_def["merge_keys"]
        
        # 按照约束细则严格定义的融合键配置
        if entity_type == "ListedCompany":
            # 公司节点融合规则：(com_name, stock_code)
            return ["com_name", "stock_code"]
        elif entity_type in ["DataAssetFactor", "DataAssetFactor_v2"]:
            # 因子节点融合规则：(fct_name, com_name, fct_code, year)
            return ["fct_name", "com_name", "fct_code", "year"]
        elif entity_type in ["MultiTypeDataAssetFactor", "MultiTypeDataAssetFactor_v2"]:
            # 多类型因子节点融合规则：(fct_name, com_name, fct_code, year)
            return ["fct_name", "com_name", "fct_code", "year"]
        else:
            # 默认情况：使用名称字段
            logger.warning(f"⚠️ 未知的实体类型: {entity_type}, 使用默认融合策略")
            return ["name"] if "name" in rule_def.get("properties_map", {}) else ["entity_name"]

    def _create_new_entity_with_missing_keys(self, entity_type: str, properties: Dict, 
                                           fusion_start_time: datetime, missing_keys: List[str]) -> Dict:
        """
        当融合键字段缺失时创建新实体的辅助方法
        """
        fusion_operation = "CREATE_NEW_MISSING_KEYS"
        new_entity_id = f"missing_keys_{str(uuid.uuid4())[:8]}"
        
        fusion_end_time = datetime.now()
        fusion_duration = (fusion_end_time - fusion_start_time).total_seconds() * 1000
        
        logger.info(f"🆕 创建缺失键实体 - 实体类型: {entity_type}")
        logger.info(f"📊 创建统计 - 节点ID: {new_entity_id}")
        logger.info(f"📊 缺失字段: {missing_keys}")
        logger.info(f"📊 耗时: {fusion_duration:.2f}ms")
        
        return {
            "global_entity_id": new_entity_id,
            "entity_type": entity_type,
            "properties": properties,
            "fusion_info": {
                "operation": fusion_operation,
                "missing_keys": missing_keys,
                "fusion_time": fusion_start_time.isoformat(),
                "fusion_duration_ms": fusion_duration
            }
        }
    
    def _create_non_global_entity(self, entity_type: str, properties: Dict, company_constraint: str = None) -> Dict:
        """
        创建不可融合节点
        
        不可融合节点：不可基于属性匹配进行融合
        包括Evidence、Event、Document等节点类型
        支持公司隔离原则：不同公司之间的因子节点和证据节点禁止融合
        
        Args:
            entity_type: 实体类型
            properties: 实体属性
            company_constraint: 公司隔离约束，用于确保节点不跨公司融合
        """
        if not entity_type:
            # 返回错误节点
            return {
                "global_entity_id": f"error_non_global_{str(uuid.uuid4())[:8]}",
                "entity_type": "ErrorNode",
                "properties": {"error": "Empty entity type"}
            }
        
        # 为不可融合节点生成稳定ID（证据类按chunk与因子构造）
        node_id = None
        try:
            if entity_type == "Evidence" and properties.get("chunk_id") and properties.get("fct_name"):
                node_id = f"evidence_{properties.get('chunk_id')}_{properties.get('fct_name')}"
            elif entity_type == "MultiTypeEvidence" and properties.get("chunk_id") and properties.get("fct_name"):
                node_id = f"multievidence_{properties.get('chunk_id')}_{properties.get('fct_name')}"
        except Exception:
            node_id = None
        if not node_id:
            node_id = f"{entity_type.lower()}_{str(uuid.uuid4())[:8]}"
        
        # 创建基本属性
        basic_properties = properties.copy()
        # 确保 entity_type 字段存在
        basic_properties["entity_type"] = entity_type
        
        # 添加公司隔离约束到属性中（如果提供）
        if company_constraint:
            basic_properties["company_constraint"] = company_constraint
        
        # 返回结果
        return {
            "global_entity_id": node_id,
            "entity_type": entity_type,
            "properties": basic_properties
        }
    
    def _build_evidence_vector_records(self, chunk: ChunkResult, doc_meta: Dict) -> List[Dict]:
        """
        基于证据节点构建向量记录（一个证据→一条向量）
        """
        records: List[Dict] = []
        chunk_dict = chunk.dict()
        extracted_attributes = chunk_dict.get("metadata", {}).get("extracted_attributes", {})

        base_meta = {
            "com_name": doc_meta.get("com_name", ""),
            "stock_code": doc_meta.get("stock_code", ""),
            "year": doc_meta.get("year", ""),
            "release_time": doc_meta.get("release_time", ""),
            "source_name": doc_meta.get("source_name", ""),
            "title": doc_meta.get("title", "")
        }

        def build_graph_ids_single(fct_name: str) -> List[str]:
            chunk_id = chunk.chunk_id
            com_rule_ids = [
                f"company_{base_meta.get('com_name', '')}",
                f"globalentity_{base_meta.get('com_name', '')}",
                f"listedcompany_{base_meta.get('com_name', '')}"
            ]
            company_id = next((self.id_map.get(rid) for rid in com_rule_ids if self.id_map.get(rid)), None)
            factor_id = self.id_map.get(f"factor_{chunk_id}_{fct_name}")
            evidence_id = self.id_map.get(f"evidence_{chunk_id}_{fct_name}")
            ids = []
            if company_id: ids.append(company_id)
            if factor_id: ids.append(factor_id)
            if evidence_id: ids.append(evidence_id)
            return ids

        def build_graph_ids_multi(factor_type: str, fct_name: str) -> List[str]:
            chunk_id = chunk.chunk_id
            com_rule_ids = [
                f"company_{base_meta.get('com_name', '')}",
                f"globalentity_{base_meta.get('com_name', '')}",
                f"listedcompany_{base_meta.get('com_name', '')}"
            ]
            company_id = next((self.id_map.get(rid) for rid in com_rule_ids if self.id_map.get(rid)), None)
            factor_id = self.id_map.get(f"multifactor_{chunk_id}_{factor_type}_{fct_name}")
            evidence_id = self.id_map.get(f"multievidence_{chunk_id}_{fct_name}")
            ids = []
            if company_id: ids.append(company_id)
            if factor_id: ids.append(factor_id)
            if evidence_id: ids.append(evidence_id)
            return ids

        # 多因子：为每个因子生成一条记录
        multiple_factors = extracted_attributes.get("multiple_factors", []) or []
        if multiple_factors:
            for factor in multiple_factors:
                fct_name = factor.get("fct_name", "")
                fct_val_normal = factor.get("fct_val_normal", 0)
                reason_for_evidence = factor.get("reason_for_evidence", "")
                source_content = factor.get("source_content", chunk.text)
                factor_type = factor.get("factor_type", "unknown")

                vector_data = {
                    **base_meta,
                    "fct_name": fct_name,
                    "fct_val_normal": fct_val_normal,
                    "reason_for_evidence": reason_for_evidence,
                    "source_content": source_content
                }

                records.append({
                    "chunk_id": chunk.chunk_id,
                    "source_document_id": chunk.source_document_id,
                    "text": chunk.text,
                    "embedding": None,
                    "source_metadata": chunk.source_metadata.dict() if chunk.source_metadata else {},
                    "vector_data": vector_data,
                    "graph_entity_ids": build_graph_ids_multi(factor_type, fct_name)
                })
        else:
            # 单因子：构建一条证据记录
            fct_name = extracted_attributes.get("fct_name", "")
            fct_val_normal = extracted_attributes.get("fct_val_normal", 0)
            reason_for_evidence = extracted_attributes.get("reason_for_evidence", "")
            source_content = extracted_attributes.get("source_content", chunk.text)

            vector_data = {
                **base_meta,
                "fct_name": fct_name,
                "fct_val_normal": fct_val_normal,
                "reason_for_evidence": reason_for_evidence,
                "source_content": source_content
            }

            records.append({
                "chunk_id": chunk.chunk_id,
                "source_document_id": chunk.source_document_id,
                "text": chunk.text,
                "embedding": None,
                "source_metadata": chunk.source_metadata.dict() if chunk.source_metadata else {},
                "vector_data": vector_data,
                "graph_entity_ids": build_graph_ids_single(fct_name)
            })

        return records
    
    def _prepare_vector_data(self, doc: DocumentProcessingResult, vector_mapping: Dict) -> List[Dict]:
        """
        准备文档的向量数据
        """
        vector_records = []
        doc_data = doc.dict()
        
        # 处理每个分块
        for chunk in doc.chunks:
            chunk_data = chunk.dict()
            attributes = {}
            
            # 获取提取的属性
            extracted_attributes = chunk_data.get("metadata", {}).get("extracted_attributes", {})
            
            # 处理属性映射
            if vector_mapping and "attributes_map" in vector_mapping:
                for attr_name, attr_path in vector_mapping["attributes_map"].items():
                    # 从路径获取值
                    value = _get_value_from_path({**doc_data, **chunk_data}, attr_path)
                    
                    # 对于关键属性，如果路径获取失败，尝试直接从extracted_attributes获取
                    if value is None and attr_name in ["factor_type", "reason_for_evidence", "fct_val_normal", "source_content"]:
                        value = extracted_attributes.get(attr_name)
                    if value:
                        attributes[attr_name] = value
            
            # 处理多因子数据
            if "multiple_factors" in extracted_attributes and extracted_attributes["multiple_factors"]:
                for factor in extracted_attributes["multiple_factors"]:
                    factor_name = factor.get("fct_name", "unknown")
                    attributes[f"factor_{factor_name}_name"] = factor_name
                    attributes[f"factor_{factor_name}_val"] = factor.get("fct_val_normal", "")
                    attributes[f"factor_{factor_name}_reason"] = factor.get("reason_for_evidence", "")
                    attributes[f"factor_{factor_name}_source"] = factor.get("source_content", "")
            
            # 创建向量记录
            record = {
                "chunk_id": chunk.chunk_id,
                "source_document_id": doc.document_id,
                "text": chunk.text,
                "embedding": chunk.embedding,
                "metadata": attributes,  # This field will be saved as `vector_data` in Milvus
                "source_metadata": chunk.source_metadata.dict() if chunk.source_metadata else {},
                "vector_data": attributes,
                "graph_data": None
            }
            vector_records.append(record)
        
        return vector_records
