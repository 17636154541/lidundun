#!/usr/bin/env python
# -*- coding: utf-8 -*-
import json
import uuid
import datetime
from typing import List, Dict, Any, Optional

from core.database import MilvusConnector, Neo4jConnector
from models.schemas import ChunkResult, GlobalEntity
from core.log_util import CLog
from config import (
    MILVUS_HOST, MILVUS_PORT,
    NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, NEO4J_DATABASE,
    LLM_API_KEY, LLM_BASE_URL
)

class DatabaseOperations:
    def __init__(self, milvus_host: str = MILVUS_HOST, milvus_port: str = MILVUS_PORT, 
                 neo4j_uri: str = NEO4J_URI, neo4j_user: str = NEO4J_USER, 
                 neo4j_password: str = NEO4J_PASSWORD, neo4j_db: str = NEO4J_DATABASE, 
                 api_key: str = LLM_API_KEY, base_url: str = LLM_BASE_URL):
        self.milvus = MilvusConnector(host=milvus_host, port=milvus_port, api_key=api_key, base_url=base_url)
        self.neo4j = Neo4jConnector(uri=neo4j_uri, user=neo4j_user, password=neo4j_password, db=neo4j_db)

    def vector_search(self, collection_name: str, query_text: str, top_k: int = 5, 
                      filters: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        with CLog("Vector Search", content_overview=f"Collection: {collection_name}", item_count=top_k) as log:
            results = self.milvus.search(collection_name, query_text, top_k)
            log.item_count = len(results)
            return results

    def vector_update_chunk(self, collection_name: str, chunk: ChunkResult, schema_config: Optional[Dict[str, int]] = None) -> bool:
        with CLog("Update Vector Chunk", content_overview=f"ID: {chunk.chunk_id}"):
            self.milvus.save_chunk(collection_name, chunk, schema_config)
            return True

    def vector_delete_chunks(self, collection_name: str, chunk_ids: List[str]) -> bool:
        with CLog("Delete Vector Chunks", content_overview=f"Collection: {collection_name}", item_count=len(chunk_ids)):
            self.milvus.delete_chunks(collection_name, chunk_ids)
            return True

    def graph_find_node_by_id(self, node_id: str) -> Optional[Dict[str, Any]]:
        with CLog("Find Node by ID", content_overview=f"ID: {node_id}"):
            query = "MATCH (n {global_entity_id: $node_id}) RETURN properties(n) as props, labels(n) as labels"
            cursor = self.neo4j.graph.run(query, node_id=node_id)
            rows = cursor.data()
            if rows:
                row = rows[0]
                node_data = dict(row.get("props", {}))
                node_data["labels"] = row.get("labels", [])
                return node_data
            return None

    def find_global_entity(self, name: str, entity_type: str, domain: str) -> Optional[Dict[str, Any]]:
        """Finds a global entity by its canonical name or aliases within a specific domain."""
        with CLog("Find Global Entity", content_overview=f"Name: {name}, Type: {entity_type}, Domain: {domain}"):
            return self.neo4j.find_global_entity(name, entity_type, domain)
    
    def search_global_entities_by_conditions(self, entity_type: str, conditions: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        根据多个条件搜索全局实体
        
        Args:
            entity_type: 实体类型
            conditions: 搜索条件字典，键为属性名，值为期望值
            
        Returns:
            匹配条件的实体列表
        """
        with CLog("Search Global Entities by Conditions", content_overview=f"Entity Type: {entity_type}, Conditions: {conditions}"):
            return self.neo4j.search_global_entities_by_conditions(entity_type, conditions)

    def create_global_entity(self, entity: GlobalEntity) -> Dict[str, Any]:
        """Creates a new GlobalEntity node."""
        with CLog("Create Global Entity", content_overview=f"ID: {entity.global_entity_id}"):
            return self.neo4j.create_global_entity(entity)

    def save_processed_data(self, collection_name: str, graph_data: Dict[str, List], vector_data: List[Dict], recreate_collection: bool = False, schema_config: Optional[Dict[str, int]] = None):
        """
        Saves the output from the KnowledgeFusor to the databases.
        This is the new primary save method for RULE_V2.
        """
        with CLog("Save Fused Data", item_count=len(vector_data)):
            # 1. Ensure Milvus collection exists
            self._ensure_collection_exists(collection_name, recreate=recreate_collection, schema_config=schema_config)
            
            # 2. Save vector data
            if vector_data:
                with CLog("Save Vector Records", item_count=len(vector_data)):
                    self.milvus.save_records(collection_name, vector_data, schema_config)

            # 3. Save graph data
            if graph_data.get("nodes") or graph_data.get("edges"):
                with CLog("Save Fused Graph Data"):
                    self.neo4j.save_fused_graph(graph_data)
            
            return True

    def get_consistency_counts(self, collection_name: str) -> Dict[str, int]:
        with CLog("Consistency Counts", content_overview=f"Collection: {collection_name}"):
            try:
                collection = self.milvus.get_or_create_collection(collection_name)
                vector_records = collection.num_entities
            except Exception:
                vector_records = 0

            try:
                res_evi = self.neo4j.graph.run("MATCH (n:Evidence) RETURN count(n) as c").single()
                evidence_nodes = int(res_evi["c"]) if res_evi else 0
            except Exception:
                evidence_nodes = 0

            try:
                res_multi = self.neo4j.graph.run("MATCH (n:MultiTypeEvidence) RETURN count(n) as c").single()
                multievidence_nodes = int(res_multi["c"]) if res_multi else 0
            except Exception:
                multievidence_nodes = 0

            total_evidence = evidence_nodes + multievidence_nodes
            return {
                "vector_records": vector_records,
                "evidence_nodes": evidence_nodes,
                "multievidence_nodes": multievidence_nodes,
                "total_evidence": total_evidence,
            }

    def _ensure_collection_exists(self, collection_name: str, recreate: bool = False, schema_config: Optional[Dict[str, int]] = None):
        with CLog("Ensure Collection Exists", content_overview=f"Collection: {collection_name}"):
            if recreate and self.milvus.collection_exists(collection_name):
                with CLog("Drop Collection"):
                    self.milvus.drop_collection(collection_name)
            if not self.milvus.collection_exists(collection_name):
                with CLog("Create Collection"):
                    self.milvus.create_collection(collection_name, schema_config=schema_config)

    def save_chunk(self, collection_name: str, chunk: ChunkResult, recreate_collection: bool = False, schema_config: Optional[Dict[str, int]] = None) -> bool:
        with CLog("Save Chunk", content_overview=f"ID: {chunk.chunk_id}"):
            # Set the insertion timestamp right before saving
            chunk.insertion_date = datetime.datetime.now(datetime.timezone.utc)
            
            self._ensure_collection_exists(collection_name, recreate=recreate_collection, schema_config=schema_config)
            self.vector_update_chunk(collection_name, chunk, schema_config=schema_config)
            if chunk.graph_data:
                with CLog("Save Graph Data"):
                    self.neo4j.save_chunk_graph(chunk)
            return True

    def delete_chunk(self, collection_name: str, chunk_id: str) -> bool:
        with CLog("Delete Chunk", content_overview=f"ID: {chunk_id}"):
            self.vector_delete_chunks(collection_name, [chunk_id])
            with CLog("Delete Graph Data"):
                self.neo4j.delete_chunk_graph([chunk_id])
            return True
