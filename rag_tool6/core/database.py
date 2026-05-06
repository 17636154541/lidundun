"""
数据库连接模块
该模块提供了与 Milvus 向量数据库和 Neo4j 图数据库交互的功能，
包括文本嵌入向量生成、数据存储和图谱构建等功能。
"""

import json
import uuid
import time
from typing import List, Dict, Any, Optional
from pymilvus import connections, Collection, utility, FieldSchema, DataType, CollectionSchema
from loguru import logger
from py2neo import Graph, Node, Relationship, Subgraph
from fastapi.encoders import jsonable_encoder

from models.schemas import ChunkResult, GlobalEntity, VectorEnrichmentRule
from core.llm_processor import LLMProcessor
from config import (
    MILVUS_HOST, MILVUS_PORT,
    NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, NEO4J_DATABASE,
    EMBEDDING_BASE_URL, EMBEDDING_API_KEY, EMBEDDING_MODEL
)


class MilvusConnector:
    """
    Milvus向量数据库连接器
    
    负责与Milvus向量数据库的连接和数据存储操作。
    支持集合的创建、管理和数据的插入、更新、删除等操作。
    """
    
    def __init__(self, host: str = MILVUS_HOST, port: str = MILVUS_PORT, api_key: str = None, base_url: str = None, model: str = None):
        """
        初始化Milvus连接器
        
        Args:
            host: Milvus服务器地址
            port: Milvus服务器端口
            api_key: OpenAI API密钥
            base_url: API的基础URL
            
        Raises:
            Exception: 当连接失败时抛出
        """
        try:
            connections.connect(alias="default", host=host, port=port)
            logger.info("成功连接到Milvus。")
        except Exception as e:
            logger.error(f"连接Milvus失败: {e}", exc_info=True)
            raise
        # 初始化一个通用的 LLM 处理器用于生成嵌入向量
        dummy_rule = VectorEnrichmentRule(prompt="", output_schema={}, vectorize_fields=[])
        self.embedder = LLMProcessor(
            rule=dummy_rule,
            api_key=api_key or EMBEDDING_API_KEY, 
            base_url=base_url or EMBEDDING_BASE_URL,
            model=model or EMBEDDING_MODEL
        )

    def collection_exists(self, collection_name: str) -> bool:
        """检查集合是否存在"""
        return utility.has_collection(collection_name)

    def create_collection(self, collection_name: str, dim: int = 1024, schema_config: Optional[Dict[str, int]] = None):
        """创建集合"""
        if self.collection_exists(collection_name):
            return
        
        schema_config = schema_config or {}
        max_length = schema_config.get("max_length", 256)
        max_capacity = schema_config.get("max_capacity", 4096)

        fields = [
            FieldSchema(name="vector_id", dtype=DataType.VARCHAR, max_length=64, is_primary=True),
            FieldSchema(name="chunk_id", dtype=DataType.VARCHAR, max_length=64),
            FieldSchema(name="doc_id", dtype=DataType.VARCHAR, max_length=64),
            FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
            FieldSchema(name="source_metadata", dtype=DataType.JSON),
            FieldSchema(name="vector_data", dtype=DataType.JSON),
            FieldSchema(name="graph_entity_ids", dtype=DataType.ARRAY, element_type=DataType.VARCHAR, max_length=max_length, max_capacity=max_capacity),
            FieldSchema(name="create_time", dtype=DataType.VARCHAR, max_length=32),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=dim)
        ]
        
        schema = CollectionSchema(fields, "Generic RAG with dynamic schema", enable_dynamic_field=True)
        collection = Collection(collection_name, schema)
        index_params = {
            "metric_type": "L2",
            "index_type": "IVF_FLAT",
            "params": {"nlist": 1024}
        }
        collection.create_index("embedding", index_params)

    def drop_collection(self, collection_name: str):
        """删除集合"""
        if self.collection_exists(collection_name):
            utility.drop_collection(collection_name)

    def get_or_create_collection(self, collection_name: str, dim: int = 1024, schema_config: Optional[Dict[str, int]] = None) -> Collection:
        """
        获取集合，如果不存在则创建
        """
        if not self.collection_exists(collection_name):
            self.create_collection(collection_name, dim, schema_config)
        return Collection(collection_name)

    def save_chunk(self, collection_name: str, chunk: ChunkResult, schema_config: Optional[Dict[str, int]] = None):
        """
        Saves a single ChunkResult to Milvus.
        This is an upsert operation.

        Args:
            collection_name: The target collection name.
            chunk: The ChunkResult object to save, with the embedding pre-calculated.
            schema_config: Milvus schema configuration for array fields.
        """
        collection = self.get_or_create_collection(collection_name, schema_config=schema_config)

        embedding = chunk.embedding
        if not embedding or len(embedding) != 1024:
            logger.warning(f"分片 {chunk.chunk_id} 的向量为空或维度不正确，将使用零向量。")
            embedding = [0.0] * 1024
        
        # 准备插入的数据
        # 统一字符串时间戳格式：YYYY-MM-DD HH:MM:SS.mmm
        ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()) + ".%03d" % int((time.time() % 1) * 1000)
        # 生成vector_id（兼容legacy：使用chunk_id）
        vector_id = chunk.chunk_id
        data = [{
            "vector_id": vector_id,
            "chunk_id": chunk.chunk_id,
            "doc_id": getattr(chunk, "source_document_id", None) or getattr(chunk, "doc_id", None) or "",
            "text": chunk.text,
            "source_metadata": json.loads(chunk.source_metadata.json()) if chunk.source_metadata else {},
            "vector_data": chunk.vector_data,
            "graph_entity_ids": chunk.graph_entity_ids or [],
            "create_time": ts,
            "embedding": embedding
        }]
        
        # 插入或更新数据
        try:
            collection.upsert(data)
            logger.info(f"成功将分片 {chunk.chunk_id} 保存到集合 {collection_name}")
        except Exception as e:
            logger.error(f"保存分片到集合 {collection_name} 时出错: {e}", exc_info=True)
            raise

    def save_records(self, collection_name: str, records: List[Dict[str, Any]], schema_config: Optional[Dict[str, int]] = None):
        """
        批量保存证据级向量记录。若缺少embedding则基于证据source_content生成。
        """
        collection = self.get_or_create_collection(collection_name, schema_config=schema_config)
        batch = []
        import hashlib
        for rec in records:
            emb = rec.get("embedding")
            text = rec.get("text", "")
            vd = rec.get("vector_data", {}) or {}
            source_content = vd.get("source_content") or text
            if not emb or not isinstance(emb, list) or len(emb) != 1024:
                try:
                    emb = self.embedder.get_embedding(source_content)
                except Exception:
                    emb = [0.0] * 1024
            ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()) + ".%03d" % int((time.time() % 1) * 1000)
            # 生成证据级vector_id，确保同一chunk的不同证据可并存
            fct_name = (vd.get("fct_name") or "").strip()
           
            base_id = rec.get("chunk_id", "")
            raw_id = f"{base_id}||{fct_name}"
            h = hashlib.sha1(raw_id.encode("utf-8")).hexdigest()  # 40 chars
            vector_id = f"v_{h}"
            if not base_id:
                import uuid as _uuid
                vector_id = f"v_{str(_uuid.uuid4())[:24]}"
            batch.append({
                "vector_id": vector_id,
                "chunk_id": base_id,
                "doc_id": rec.get("doc_id") or rec.get("source_document_id") or "",
                "text": text,
                "source_metadata": rec.get("source_metadata", {}),
                "vector_data": vd,
                "graph_entity_ids": rec.get("graph_entity_ids") or [],
                "create_time": ts,
                "embedding": emb
            })
        try:
            if batch:
                collection.upsert(batch)
                logger.info(f"成功保存 {len(batch)} 条证据向量记录到集合 {collection_name}")
        except Exception as e:
            logger.error(f"批量保存向量记录到集合 {collection_name} 失败: {e}", exc_info=True)
            raise

    def search(self, collection_name: str, query_text: str, top_k: int = 5) -> List[Dict]:
        """
        在指定集合中搜索与查询文本最相似的分片
        
        Args:
            collection_name: 集合名称
            query_text: 查询文本
            top_k: 返回最相似的K个结果
            
        Returns:
            包含相似分片信息的字典列表
        """
        # 获取或创建目标集合
        collection = self.get_or_create_collection(collection_name)
        collection.load()  # 加载集合到内存以进行搜索
        
        # 为查询文本生成嵌入向量
        query_embedding = self.embedder.get_embedding(query_text)
        logger.info(f"查询文本向量化完成，维度: {len(query_embedding)}")
        
        # 执行向量相似性搜索
        search_params = {
            "metric_type": "L2",
            "params": {"nprobe": 10}
        }
        results = collection.search(
            data=[query_embedding],
            anns_field="embedding",
            param=search_params,
            limit=top_k,
            # CRITICAL FIX: Added 'graph_entity_ids' to the output fields to be retrieved.
            output_fields=["chunk_id", "doc_id", "text", "source_metadata", "vector_data", "graph_entity_ids"]
        )
        
        # 处理搜索结果
        search_results = []
        for hits in results:
            for hit in hits:
                entity_data = {
                    "chunk_id": hit.entity.get("chunk_id"),
                    "doc_id": hit.entity.get("doc_id"),
                    "text": hit.entity.get("text"),
                    "vector_data": hit.entity.get("vector_data"),
                    "distance": hit.distance,
                }
                try:
                    ge = hit.entity.get("graph_entity_ids")
                    entity_data["graph_entity_ids"] = list(ge) if ge is not None else []
                except Exception:
                    entity_data["graph_entity_ids"] = []
                metadata_json = hit.entity.get("source_metadata")
                if metadata_json:
                    entity_data["source_metadata"] = metadata_json
                search_results.append(entity_data)
        
        logger.info(f"搜索完成，返回 {len(search_results)} 个结果")
        return search_results

    def delete_chunks(self, collection_name: str, chunk_ids: List[str]):
        """根据ID从Milvus集合中删除一个或多个分片。"""
        if not utility.has_collection(collection_name):
            logger.warning(f"集合 '{collection_name}' 不存在。无需删除。")
            return
        
        collection = Collection(collection_name)
        expr = f"chunk_id in {json.dumps(chunk_ids)}"
        
        try:
            collection.delete(expr)
            collection.load() # 删除后加载是一个好习惯
            logger.info(f"成功从Milvus删除分片 {chunk_ids}。")
        except Exception as e:
            logger.error(f"从Milvus删除分片失败: {e}", exc_info=True)
            raise

class Neo4jConnector:
    """负责Neo4j数据库的连接和数据存储。"""
    def __init__(self, uri: str = NEO4J_URI, user: str = NEO4J_USER, password: str = NEO4J_PASSWORD, db: str = NEO4J_DATABASE):
        try:
            self.graph = Graph(uri, auth=(user, password), name=db)
            self.ensure_constraints()
            logger.info("成功连接到Neo4j。")
        except Exception as e:
            logger.error(f"连接Neo4j失败: {e}", exc_info=True)
            raise

    def ensure_constraints(self):
        """Ensures that unique constraints are created for GlobalEntity nodes."""
        try:
            # Drop the old constraint if it exists to replace it with the composite one.
            try:
                self.graph.schema.drop_uniqueness_constraint("GlobalEntity", "global_entity_id")
                logger.info("成功移除旧的GlobalEntity唯一性约束。")
            except Exception:
                pass # Constraint might not exist, which is fine.

            # Create a composite uniqueness constraint on domain and global_entity_id
            self.graph.run("""
            CREATE CONSTRAINT IF NOT EXISTS FOR (e:GlobalEntity)
            REQUIRE (e.domain, e.global_entity_id) IS UNIQUE
            """)
            logger.info("成功确认Neo4j中GlobalEntity的(domain, global_entity_id)复合唯一性约束。")
        except Exception as e:
            logger.warning(f"无法创建Neo4j唯一性约束 (可能已存在或配置问题): {e}")

    def find_global_entity(self, name: str, entity_type: str, domain: str) -> Optional[Dict[str, Any]]:
        """Finds a global entity by its canonical name or aliases within a specific domain."""
        logger.info(f"在领域 '{domain}' 中搜索全局实体: 名称='{name}', 类型='{entity_type}'")

        query = """
        MATCH (e:GlobalEntity {entity_type: $entity_type, domain: $domain})
        WHERE e.canonical_name = $name OR $name IN e.aliases
        RETURN e
        """
        try:
            result = self.graph.run(query, entity_type=entity_type, name=name, domain=domain).data()
            if result:
                logger.success(f"找到全局实体: {result[0]['e']['global_entity_id']} in domain {domain}")
                return result[0]['e']
            return None
        except Exception as e:
            logger.error(f"在领域 '{domain}' 中搜索实体 '{name}' 时出错: {e}", exc_info=True)
            raise e

    def search_global_entities_by_conditions(self, entity_type: str, conditions: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        根据多个条件搜索全局实体
        
        Args:
            entity_type: 实体类型
            conditions: 搜索条件字典，键为属性名，值为期望值
            
        Returns:
            匹配条件的实体列表
        """
        logger.info(f"搜索全局实体: 类型='{entity_type}', 条件={conditions}")
        
        # 构建基于条件的查询
        where_clauses = []
        params = {'entity_type': entity_type}
        
        for key, value in conditions.items():
            param_name = f"cond_{key}"
            params[param_name] = value
            where_clauses.append(f"e.{key} = ${param_name}")
        
        # 如果没有条件，至少要指定entity_type
        if not conditions:
            where_clauses.append("TRUE")
        
        query = f"""
        MATCH (e:GlobalEntity)
        WHERE e.entity_type = $entity_type
        {'AND ' + ' AND '.join(where_clauses) if where_clauses else ''}
        RETURN e
        ORDER BY e.global_entity_id
        """
        
        try:
            result = self.graph.run(query, **params).data()
            entities = [item['e'] for item in result]
            logger.success(f"找到 {len(entities)} 个匹配条件的全局实体")
            return entities
        except Exception as e:
            logger.error(f"搜索全局实体时出错: {e}", exc_info=True)
            raise e

    def create_global_entity(self, entity: GlobalEntity) -> Dict[str, Any]:
        """Creates a new GlobalEntity node in Neo4j."""
        query = """
        CREATE (e:GlobalEntity)
        SET e = $props
        RETURN e
        """
        # 使用 jsonable_encoder 确保所有数据都是 JSON 可序列化的
        props = jsonable_encoder(entity)
        
        # 确保name字段正确设置（与canonical_name保持一致）
        props['name'] = entity.canonical_name
        
        # 如果properties中包含stock_code，将其提取到顶层属性
        if 'properties' in props and isinstance(props['properties'], dict) and 'stock_code' in props['properties']:
            props['stock_code'] = props['properties']['stock_code']
        
        # 然后遍历字典，将嵌套的字典或列表转换为 JSON 字符串
        for key, value in props.items():
            if isinstance(value, (dict, list)):
                props[key] = json.dumps(value)

        result = self.graph.run(query, props=props).data()
        return result[0]['e']

    def save_fused_graph(self, graph_data: Dict[str, List[Dict]]):
        """Saves graph data that has been processed by the KnowledgeFusor."""
        nodes = graph_data.get("nodes", [])
        edges = graph_data.get("edges", [])

        if not nodes and not edges:
            logger.debug("No fused graph data to save.")
            return

        tx = self.graph.begin()
        try:
            # Upsert nodes using global_entity_id
            for node in nodes:
                # Safer way to handle dynamic labels and properties
                tx.run(
                    """
                    MERGE (n {global_entity_id: $global_entity_id})
                    ON CREATE SET n = $properties, n.global_entity_id = $global_entity_id
                    ON MATCH SET n += $properties
                    SET n:%s
                    """ % node['entity_type'], # Safely format the label
                    global_entity_id=node["global_entity_id"],
                    properties=node["properties"]
                )

            # Upsert edges
            for edge in edges:
                # 确保label字段存在
                edge_label = edge.get("label", edge.get("relationship_type", "DEFAULT_EDGE")).replace(" ", "_").upper()
                # 处理不同的边数据结构
                source_id = edge.get("source_id", edge.get("source_node_id"))
                target_id = edge.get("target_id", edge.get("target_node_id"))
                edge_id = edge.get("id", str(uuid.uuid4()))
                properties = edge.get("properties", {})
                
                if not source_id or not target_id:
                    logger.warning(f"边缺少必要的节点ID信息: {edge}")
                    continue
                    
                tx.run(
                    """
                    MATCH (a {global_entity_id: $source_id})
                    MATCH (b {global_entity_id: $target_id})
                    MERGE (a)-[r:%s {id: $edge_id}]->(b)
                    SET r += $properties
                    """ % edge_label,
                    source_id=source_id,
                    target_id=target_id,
                    edge_id=edge_id,
                    properties=properties
                )
            self.graph.commit(tx)
            logger.info(f"Successfully saved fused graph with {len(nodes)} nodes and {len(edges)} edges.")
        except Exception as e:
            logger.error(f"Failed to save fused graph data: {e}", exc_info=True)
            if tx:
                self.graph.rollback(tx)
            raise
    
    def save_chunk_graph(self, chunk: ChunkResult):
        """
        使用幂等的MERGE操作将单个ChunkResult的图数据保存到Neo4j中。
        """
        if not chunk.graph_data or (not chunk.graph_data.nodes and not chunk.graph_data.edges):
            logger.debug(f"分片 {chunk.chunk_id} 没有图数据需要保存。")
            return

        # 添加JSON导入
        import json

        tx = self.graph.begin()
        try:
            # 定义处理属性的辅助函数
            def process_properties(props):
                """处理属性，确保没有嵌套的Map对象"""
                processed = props.copy()
                for key, value in list(processed.items()):
                    if isinstance(value, dict):
                        # 将Map对象转换为字符串
                        processed[key] = json.dumps(value)
                    elif isinstance(value, list):
                        # 处理列表中的嵌套对象
                        for i, item in enumerate(value):
                            if isinstance(item, dict):
                                value[i] = json.dumps(item)
                    # 确保属性名不包含特殊字符
                    if key != key.replace(" ", "_"):
                        processed[key.replace(" ", "_")] = processed.pop(key)
                return processed

            # 创建/更新节点
            for node_data in chunk.graph_data.nodes:
                node_id = node_data.id
                if not node_id:
                    continue

                labels = node_data.type or "GenericNode"
                
                # 将Pydantic模型的属性与`properties`字典合并
                props = node_data.properties.copy()
                props['id'] = node_data.id
                props['label'] = node_data.label
                props['type'] = node_data.type
                props["vector_store_id"] = chunk.chunk_id

                if node_data.source_metadata:
                    props.update(node_data.source_metadata.dict(exclude_none=True))

                props = process_properties(props)

                try:
                    tx.run(
                        f"MERGE (n:{labels} {{id: $id}}) SET n = $props",
                        id=node_id,
                        props=props
                    )
                except Exception as e:
                    logger.warning(f"使用标签保存节点失败，尝试不限制标签: {e}")
                    tx.run(
                        "MERGE (n {id: $id}) SET n = $props",
                        id=node_id,
                        props=props
                    )

            # 创建/更新边
            for edge_data in chunk.graph_data.edges:
                source_id = edge_data.source_id
                target_id = edge_data.target_id
                if not source_id or not target_id:
                    continue

                label = (edge_data.label or "RELATED_TO").replace(" ", "_").upper()
                
                # 将Pydantic模型的属性与`properties`字典合并
                props = edge_data.properties.copy()
                props['source_id'] = edge_data.source_id
                props['target_id'] = edge_data.target_id
                props['label'] = edge_data.label
                props["vector_store_id"] = chunk.chunk_id

                if edge_data.source_metadata:
                    props.update(edge_data.source_metadata.dict(exclude_none=True))

                props = process_properties(props)

                source_type = next((n.type for n in chunk.graph_data.nodes if n.id == source_id), "GenericNode")
                target_type = next((n.type for n in chunk.graph_data.nodes if n.id == target_id), "GenericNode")

                try:
                    tx.run(
                        f"""
                        MATCH (a:{source_type} {{id: $source_id}})
                        MATCH (b:{target_type} {{id: $target_id}})
                        MERGE (a)-[r:{label}]->(b)
                        SET r = $props
                        """,
                        source_id=source_id,
                        target_id=target_id,
                        props=props
                    )
                except Exception as e:
                    logger.warning(f"使用节点类型匹配保存边失败，尝试不限制节点类型: {e}")
                    tx.run(
                        """
                        MATCH (a {id: $source_id})
                        MATCH (b {id: $target_id})
                        MERGE (a)-[r:%s]->(b)
                        SET r = $props
                        """ % label,
                        source_id=source_id,
                        target_id=target_id,
                        props=props
                    )
                
            self.graph.commit(tx)
            logger.info(f"成功将分片 {chunk.chunk_id} 的图数据保存到Neo4j。")
        except Exception as e:
            logger.error(f"保存分片 {chunk.chunk_id} 的图数据到Neo4j失败: {e}", exc_info=True)
            self.graph.rollback(tx)
            raise

    def delete_chunk_graph(self, chunk_ids: List[str]):
        """删除与给定分片ID关联的所有图节点和关系。"""
        if not chunk_ids:
            return
            
        try:
            # Corrected query to use `vector_store_id`, which is correctly populated.
            # This deletes nodes and relationships specifically linked to a vector store entry (chunk).
            query_nodes = """
            MATCH (n) WHERE n.vector_store_id IN $chunk_ids
            DETACH DELETE n
            """
            self.graph.run(query_nodes, chunk_ids=chunk_ids)

            query_edges = """
            MATCH ()-[r]->() WHERE r.vector_store_id IN $chunk_ids
            DELETE r
            """
            self.graph.run(query_edges, chunk_ids=chunk_ids)

            logger.info(f"成功从Neo4j删除与分片 {chunk_ids} 关联的图元素。")
        except Exception as e:
            logger.error(f"从Neo4j删除图元素失败: {e}", exc_info=True)
            raise
