"""
混合查询功能模块
该模块提供了向量数据库和图数据库的混合查询功能，将向量相似度搜索与图谱关系查询相结合，
返回包含完整上下文信息的结构化结果。
"""

import json
import uuid
import logging
from typing import List, Dict, Any, Optional, Tuple

from core.database_operations import DatabaseOperations
from models.schemas import ChunkResult, GraphData, SourceMetadata, VectorEnrichmentRule
from core.llm_processor import LLMProcessor
import config as config

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class HybridSearcher:
    """
    混合搜索器类
    负责执行向量库和图谱库的混合查询操作，整合两种数据源的结果。
    """

    def __init__(self, api_key: str = None, base_url: str = None, model: str = None):
        """
        初始化混合搜索器
        """
        try:
            self.db_ops = DatabaseOperations(api_key=api_key, base_url=base_url)
            # 初始化一个通用的LLM处理器，用于生成嵌入和回答
            dummy_rule = VectorEnrichmentRule(prompt="", output_schema={}, vectorize_fields=[])
            self.llm_processor = LLMProcessor(
                rule=dummy_rule,
                api_key=api_key or config.LLM_API_KEY, 
                base_url=base_url or config.LLM_BASE_URL,
                model=model or config.LLM_MODEL
            )
            logger.info("混合搜索器初始化成功")
        except Exception as e:
            logger.error(f"混合搜索器初始化失败: {e}")
            raise

    def search(self, query_text: str, collection_name: str, top_k: int = 5, graph_depth: int = 2, traceability: bool = False) -> Dict:
        """
        执行混合查询
        """
        try:
            query_vector = self.llm_processor.get_embedding(query_text)
            logger.info(f"用户问题向量化完成，向量维度: {len(query_vector)}")
        except Exception as e:
            logger.error(f"查询向量化失败: {e}", exc_info=True)
            return {"query": query_text, "error": f"查询向量化失败: {e}", "result_count": 0, "results": []}

        try:
            vector_results = self.db_ops.vector_search(collection_name, query_text, top_k)
            if not vector_results:
                logger.warning("未找到相似向量")
                return {"query": query_text, "result_count": 0, "results": []}

            results = self._process_search_results(vector_results, graph_depth)
            
            return {"query": query_text, "result_count": len(results), "results": results}
        except Exception as e:
            logger.error(f"混合查询过程中发生错误: {e}", exc_info=True)
            return {"query": query_text, "error": f"混合查询失败: {e}", "result_count": 0, "results": []}

    def _process_search_results(self, vector_results: List[Dict], graph_depth: int) -> List[Dict]:
        """
        处理向量搜索结果，并关联图谱数据。
        """
        processed_results = []
        for i, result in enumerate(vector_results):
            chunk_id = result.get("chunk_id")
            if not chunk_id:
                logger.warning(f"搜索结果 {i+1} 缺少chunk_id，跳过处理")
                continue
                
            logger.info(f"处理搜索结果 {i+1}/{len(vector_results)}，chunk_id: {chunk_id}")
            
            try:
                metadata_dict = result.get("source_metadata", {})
                source_metadata = SourceMetadata(**metadata_dict) if isinstance(metadata_dict, dict) else None
                
                chunk_info = self._get_chunk_info(chunk_id, result, source_metadata)
                
                # Correctly get graph_entity_ids from the Milvus result
                graph_entity_ids = result.get("graph_entity_ids")

                if graph_depth > 0 and graph_entity_ids:
                    try:
                        graph_relations = self._get_graph_relations(graph_entity_ids, graph_depth)
                        chunk_info["graph_relations"] = graph_relations
                    except Exception as e:
                        logger.error(f"获取图谱关系失败: {e}")
                        chunk_info["graph_relations"] = {"nodes": [], "edges": [], "root_nodes": []}
                        chunk_info["graph_error"] = str(e)
                
                processed_results.append(chunk_info)
            except Exception as e:
                logger.error(f"处理分片 {chunk_id} 时发生错误: {e}", exc_info=True)
                processed_results.append({"chunk_id": chunk_id, "error": str(e), "content": result.get("content", ""), "similarity_score": result.get("distance", 0)})
        
        return processed_results

    def _get_chunk_info(self, chunk_id: str, vector_result: Dict, source_metadata: Optional[SourceMetadata]) -> Dict:
        """
        组装分片的基础信息。
        """
        chunk_info = {
            "chunk_id": chunk_id,
            "doc_id": vector_result.get("doc_id", ""),
            "text": vector_result.get("text", ""),
            "vector_data": vector_result.get("vector_data", {}),
            "similarity_score": vector_result.get("distance", 0),
        }
        if source_metadata:
            chunk_info["source_metadata"] = source_metadata.dict()
        return chunk_info

    def _get_graph_relations(self, entity_ids: List[str], depth: int) -> Dict:
        """
        获取与一组实体ID关联的图谱关系，优先使用APOC。
        """
        if not entity_ids:
            return {"nodes": [], "edges": [], "root_nodes": []}

        try:
            # 优先使用APOC进行高效的子图查询
            graph_query = """
            MATCH (n) WHERE n.global_entity_id IN $entity_ids
            CALL apoc.path.subgraphAll(n, {maxLevel: $depth})
            YIELD nodes, relationships
            RETURN nodes, relationships
            """
            # CRITICAL FIX: Convert entity_ids to a standard list to prevent driver TypeError.
            results = self.db_ops.neo4j.graph.run(graph_query, entity_ids=list(entity_ids), depth=depth).data()
            
            all_nodes, all_edges = {}, {}
            for record in results:
                for node in record['nodes']:
                    node_id = node.get('global_entity_id')
                    if node_id and node_id not in all_nodes:
                        props = dict(node)
                        props['type'] = list(node.labels)[0] if node.labels else 'Unknown'
                        all_nodes[node_id] = props
                for rel in record['relationships']:
                    rel_id = rel.identity
                    if rel_id not in all_edges:
                        all_edges[rel_id] = {
                            "id": rel_id, "source_id": rel.start_node.get('global_entity_id'),
                            "target_id": rel.end_node.get('global_entity_id'), "label": type(rel).__name__, "properties": dict(rel)
                        }
            return {"nodes": list(all_nodes.values()), "edges": list(all_edges.values()), "root_nodes": entity_ids}
        except Exception as e:
            logger.warning(f"APOC查询失败: {e}. 回退到手动遍历方法。")
            return self._get_graph_relations_manual(entity_ids, depth)

    def _get_graph_relations_manual(self, entity_ids: List[str], depth: int) -> Dict:
        """
        手动图遍历，作为APOC失败时的备用方案。
        """
        root_nodes = [self._get_node_by_global_id(eid) for eid in entity_ids if self._get_node_by_global_id(eid)]
        graph_tree = {"nodes": [], "edges": [], "root_nodes": []}
        visited_nodes = set()
        
        for node in root_nodes:
            node_id = node.get("global_entity_id")
            if node_id and node_id not in visited_nodes:
                graph_tree["nodes"].append(node)
                visited_nodes.add(node_id)
                graph_tree["root_nodes"].append(node_id)
                self._build_graph_tree_manual(node_id, depth, visited_nodes, graph_tree)
        return graph_tree

    def _build_graph_tree_manual(self, node_id: str, depth: int, visited_nodes: set, graph_tree: Dict):
        """
        手动递归构建图谱树。
        """
        if depth <= 0: return

        try:
            relations = self._get_relations_by_node_id(node_id)
            for relation in relations:
                start_node_id = relation.get("start_node_id")
                end_node_id = relation.get("end_node_id")
                if not (start_node_id and end_node_id): continue

                target_node_id = end_node_id if start_node_id == node_id else start_node_id
                
                edge_info = {"id": relation.get("id", f"edge_{uuid.uuid4()}"), "source_id": start_node_id, "target_id": end_node_id, "label": relation.get("type"), "properties": relation.get("properties", {})}
                
                if not any(e['id'] == edge_info['id'] for e in graph_tree['edges']):
                    graph_tree['edges'].append(edge_info)

                if target_node_id not in visited_nodes:
                    target_node = self._get_node_by_global_id(target_node_id)
                    if target_node:
                        if not any(n['global_entity_id'] == target_node_id for n in graph_tree['nodes']):
                            graph_tree['nodes'].append(target_node)
                        visited_nodes.add(target_node_id)
                        self._build_graph_tree_manual(target_node_id, depth - 1, visited_nodes, graph_tree)
        except Exception as e:
            logger.error(f"构建图谱树时发生错误: {e}")

    def _get_node_by_global_id(self, node_id: str) -> Optional[Dict]:
        """
        根据全局实体ID查询节点。
        """
        query = "MATCH (n {global_entity_id: $node_id}) RETURN properties(n) as props, labels(n) as labels"
        try:
            result = self.db_ops.neo4j.graph.run(query, node_id=node_id).data()
            if result:
                node_data = result[0]['props']
                node_data['type'] = result[0]['labels'][0] if result[0]['labels'] else 'Unknown'
                node_data['global_entity_id'] = node_id
                return node_data
            return None
        except Exception as e:
            logger.error(f"根据全局ID查询节点时发生错误: {e}")
            return None

    def _get_relations_by_node_id(self, node_id: str) -> List[Dict]:
        """
        查询节点的所有关系
        """
        query = "MATCH (n {global_entity_id: $node_id})-[r]-(m) RETURN type(r) as rel_type, id(r) as rel_id, n.global_entity_id as start_node_id, m.global_entity_id as end_node_id, properties(r) as props"
        try:
            results = self.db_ops.neo4j.graph.run(query, node_id=node_id).data()
            return [{"id": r["rel_id"], "type": r["rel_type"], "start_node_id": r["start_node_id"], "end_node_id": r["end_node_id"], "properties": r["props"]} for r in results]
        except Exception as e:
            logger.error(f"查询节点关系时发生错误: {e}")
            return []
    
    def generate_natural_language_response(self, search_results: Dict, query_text: str, traceability: bool = False) -> Dict:
        try:
            context_parts, citations = [], []
            citation_map = {}

            for i, result in enumerate(search_results.get('results', [])):
                text = result.get('text', '')
                if not text: continue
                
                if traceability:
                    metadata = result.get('source_metadata', {})
                    file_name = metadata.get('file_name', '未知文件')
                    citation_key = file_name
                    if citation_key not in citation_map:
                        citation_map[citation_key] = len(citations) + 1
                        citations.append(f"[{len(citations) + 1}] {file_name}")
                    context_parts.append(f"相关信息[{citation_map[citation_key]}]: {text[:1000]}...")
                else:
                    context_parts.append(f"相关信息{i+1}: {text[:1000]}...")
            
            context_text = "\n".join(context_parts) if context_parts else "无相关信息"

            prompt_template = (
                "你是一个严谨的智能助手，需要根据提供的相关信息和其来源，回答用户的问题。\n"
                "请遵循以下要求：\n"
                "1. 回答必须完全基于提供的相关信息，禁止任何外部知识。\n"
                "2. 在回答中，对你引用的每一处信息，都必须在句末清晰地标注其来源索引，格式为 `[索引号]`。\n"
                "3. 回答要简洁明了，逻辑清晰。\n"
                "4. 如果相关信息不足以回答问题，请明确说明。\n\n"
                "用户问题: {query}\n\n相关信息:\n{context}"
            ) if traceability else (
                "你是一个智能助手，需要根据提供的相关信息，回答用户的问题。\n"
                "请遵循以下要求：\n"
                "1. 回答必须基于提供的相关信息，不要添加外部知识。\n"
                "2. 回答要简洁明了，逻辑清晰，严谨。\n"
                "3. 使用中文回答。\n"
                "4. 如果相关信息不足，请明确说明。\n\n"
                "用户问题: {query}\n\n相关信息:\n{context}"
            )
            
            prompt = prompt_template.format(query=query_text, context=context_text)
            
            messages = [{"role": "system", "content": "你是一个智能助手，擅长根据提供的信息回答用户问题。"},{"role": "user", "content": prompt}]
            
            answer = self.llm_processor._call_llm_api(messages, max_tokens=2000)

            if traceability and citations:
                answer += "\n\n参考文献:\n" + "\n".join(citations)
                
            return {"query": query_text, "natural_language_answer": answer, "search_results": search_results}
        except Exception as e:
            logger.error(f"生成自然语言回答时发生错误: {e}", exc_info=True)
            return {"query": query_text, "error": str(e), "search_results": search_results}
