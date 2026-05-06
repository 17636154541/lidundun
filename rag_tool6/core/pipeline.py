from loguru import logger
import uuid
import json
from typing import List, Dict, Any

from models.schemas import ProcessingRule, ChunkResult, DocumentProcessingResult, GraphData, Node, Edge, VectorEnrichmentRule
from core.chunker import Chunker, Document
from core.llm_processor import LLMProcessor
from core.database_operations import DatabaseOperations
from core.knowledge_fusor import KnowledgeFusor
from core.log_util import CLog

from config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL

class ProcessingPipeline:
    """
    Orchestrates the document processing pipeline.
    """

    def __init__(self, rule: ProcessingRule, api_key: str = LLM_API_KEY, base_url: str = LLM_BASE_URL, model: str = LLM_MODEL):
        with CLog("Pipeline Initialization", content_overview=f"Rule: {rule.rule_name}"):
            self.rule = rule
            self.api_key = api_key
            self.base_url = base_url
            self.model = model
            self.is_advanced_rule = rule.db_mapping is not None and rule.knowledge_extraction is not None

            # Initialize shared components
            # self.embedder is no longer needed, as LLMProcessors handle embeddings now.
            self.db_ops = DatabaseOperations(api_key=self.api_key, base_url=self.base_url)
            self.llm_processors: Dict[str, LLMProcessor] = {}

            if self.is_advanced_rule:
                # --- Advanced Rule Initialization ---
                with CLog("Advanced Rule Pipeline Initialization"):
                    self.chunker = Chunker(rule.chunking_rules[0] if rule.chunking_rules else None)
                    # Pre-initialize LLM processors for each extraction template
                    for template_name, enrichment_rule_obj in rule.knowledge_extraction.extraction_templates.items():
                        # The enrichment_rule_obj is already a VectorEnrichmentRule instance
                        # due to Pydantic's recursive model parsing.
                        self.llm_processors[template_name] = LLMProcessor(enrichment_rule_obj, api_key=api_key, base_url=base_url, model=model)
                    
                    # Initialize the classifier processor ONLY if a classification prompt is provided
                    if rule.knowledge_extraction.classification_prompt:
                        classifier_rule_obj = VectorEnrichmentRule(
                            prompt=rule.knowledge_extraction.classification_prompt,
                            output_schema={"type": "object", "properties": {"clause_type": {"type": "string"}}},
                            vectorize_fields=[] # Not used for classification, but required by model
                        )
                        self.classifier_processor = LLMProcessor(classifier_rule_obj, api_key=api_key, base_url=base_url, model=model)
                    else:
                        self.classifier_processor = None # No classification step

                    self.fusor = KnowledgeFusor(rule, self.db_ops)
            else:
                # --- Legacy Rule Initialization ---
                with CLog("Legacy Rule Pipeline Initialization"):
                    self.chunker = Chunker(rule.chunking)
                    if rule.vector_enrichment:
                        self.vector_processor = LLMProcessor(rule.vector_enrichment, api_key=api_key, base_url=base_url, model=model)
                    else:
                        self.vector_processor = None
                    if rule.graph_enrichment:
                        self.graph_processor = LLMProcessor(rule.graph_enrichment, api_key=api_key, base_url=base_url, model=model)
                    else:
                        self.graph_processor = None
    
    def process_document(self, file_name: str, content: str, structure: List[Dict[str, Any]], preview_only: bool = True) -> DocumentProcessingResult:
        """Executes the document processing pipeline based on the rule type."""
        if self.is_advanced_rule:
            return self._process_document_advanced(file_name, content, structure, preview_only)
        else:
            return self._process_document_legacy(file_name, content, structure, preview_only)

    def _process_document_advanced(self, file_name: str, content: str, structure: List[Dict[str, Any]], preview_only: bool) -> DocumentProcessingResult:
        with CLog("Advanced Document Processing", content_overview=f"File: {file_name}") as log:
            doc_id = f"doc_{uuid.uuid4()}"
            doc = Document(doc_id=doc_id, file_name=file_name, content=content, structure=structure)
            chunks = self.chunker.chunk(doc)

            processed_chunks: List[ChunkResult] = []
            for i, chunk_result in enumerate(chunks):
                with CLog(f"Chunk Processing {i+1}/{len(chunks)}", content_overview=f"ID: {chunk_result.chunk_id}"):
                    template_name = "default"
                    factor_information = "default" # Initialize factor_information to a default value
                    
                    # 1. 直接从元数据中获取factor_information，跳过分类阶段
                    extracted_data_list = []
                    # 从chunk的metadata或document的product_metadata中获取factor_information
                    factor_information = chunk_result.metadata.get("factor_information")
                    
                    # 如果chunk中没有，则尝试从rule的product_metadata中获取
                    if factor_information is None and hasattr(self.rule, 'product_metadata'):
                        factor_information = self.rule.product_metadata.get("factor_information")
                    
                    # 确保factor_information被设置到chunk的metadata中
                    if factor_information:
                        chunk_result.metadata["factor_information"] = factor_information
                        
                        # 检查是否有多个factor_information需要处理
                        factor_informations_to_process = []
                        if isinstance(factor_information, (list, set)):
                            factor_informations_to_process = list(factor_information)
                        else:
                            factor_informations_to_process = [factor_information]
                        
                        # 过滤出有效的因子列表
                        factors_to_extract = [fi for fi in factor_informations_to_process if fi.lower() != 'none']
                        
                        if factors_to_extract:
                            # 尝试获取第一个因子的处理器（假设所有因子使用相同的提取模板或默认模板）
                            first_fi = factors_to_extract[0]
                            template_name = self.rule.knowledge_extraction.clause_types_map.get(first_fi, "default")
                            extractor_proc = self.llm_processors.get(template_name)
                            
                            if extractor_proc:
                                with CLog(f"Batch Extracting factors: {factors_to_extract}"):
                                    try:
                                        # 构建批量提取的 Prompt
                                        factors_str = ", ".join(factors_to_extract)
                                        
                                        # Check if global extraction prompt is configured
                                        global_prompt = None
                                        if self.rule.knowledge_extraction and self.rule.knowledge_extraction.global_extraction_prompt:
                                            global_prompt = self.rule.knowledge_extraction.global_extraction_prompt
                                            
                                        if global_prompt:
                                            # Use global prompt and replace placeholder
                                            formatted_prompt = global_prompt.replace("{factor_information}", factors_str)
                                            batch_prompt = f"""
                                            {formatted_prompt}

                                            需要处理的文本是：
                                            ---
                                            {chunk_result.text}
                                            ---

                                            请返回一个JSON列表，列表中的每个元素对应一个因子的提取结果。
                                            每个元素必须包含 "fct_name" 字段，指明该结果对应的因子名称。
                                            
                                            JSON Schema (每个列表项):
                                            ```json
                                            {json.dumps(extractor_proc.rule.output_schema, indent=2)}
                                            ```
                                            """
                                        else:
                                            # Use original template prompt
                                            batch_prompt = f"""
                                            {extractor_proc.rule.prompt}

                                            需要处理的文本是：
                                            ---
                                            {chunk_result.text}
                                            ---

                                            请一次性提取以下所有因子的信息: {factors_str}。
                                            
                                            请返回一个JSON列表，列表中的每个元素对应一个因子的提取结果。
                                            每个元素必须包含 "fct_name" 字段，指明该结果对应的因子名称。
                                            
                                            JSON Schema (每个列表项):
                                            ```json
                                            {json.dumps(extractor_proc.rule.output_schema, indent=2)}
                                            ```
                                            """
                                        
                                        messages = [
                                            {"role": "system", "content": "You are a highly intelligent assistant that processes text and returns structured JSON data."},
                                            {"role": "user", "content": batch_prompt}
                                        ]
                                        
                                        # 调用 API
                                        response_content = extractor_proc._call_llm_api(messages)
                                        
                                        # 解析响应
                                        extracted_items = []
                                        if response_content and response_content.strip():
                                            # 简单的清理逻辑
                                            cleaned_content = response_content.strip()
                                            
                                            # 处理可能的Markdown代码块
                                            # 1. 处理 ```json 和 ``` 代码块标记
                                            if cleaned_content.startswith('```json') and '```' in cleaned_content[7:]:
                                                start_idx = 7
                                                end_idx = cleaned_content.find('```', start_idx)
                                                if end_idx != -1:
                                                    cleaned_content = cleaned_content[start_idx:end_idx].strip()
                                            # 2. 处理只有 ``` 的代码块标记
                                            elif cleaned_content.startswith('```') and '```' in cleaned_content[3:]:
                                                start_idx = 3
                                                end_idx = cleaned_content.find('```', start_idx)
                                                if end_idx != -1:
                                                    cleaned_content = cleaned_content[start_idx:end_idx].strip()
                                            # 3. 处理 `json 和 ` 代码块标记（单引号，常见于某些模型）
                                            elif cleaned_content.startswith('`json') and '`' in cleaned_content[5:]:
                                                start_idx = 5
                                                end_idx = cleaned_content.find('`', start_idx)
                                                if end_idx != -1:
                                                    cleaned_content = cleaned_content[start_idx:end_idx].strip()
                                            # 4. 处理只有 ` 的代码块标记
                                            elif cleaned_content.startswith('`') and '`' in cleaned_content[1:]:
                                                start_idx = 1
                                                end_idx = cleaned_content.find('`', start_idx)
                                                if end_idx != -1:
                                                    cleaned_content = cleaned_content[start_idx:end_idx].strip()
                                            
                                            cleaned_content = cleaned_content.strip()
                                            
                                            try:
                                                parsed_json = json.loads(cleaned_content)
                                                if isinstance(parsed_json, list):
                                                    extracted_items = parsed_json
                                                elif isinstance(parsed_json, dict):
                                                    if "items" in parsed_json and isinstance(parsed_json["items"], list):
                                                        extracted_items = parsed_json["items"]
                                                    elif "results" in parsed_json and isinstance(parsed_json["results"], list):
                                                        extracted_items = parsed_json["results"]
                                                    else:
                                                        extracted_items = [parsed_json]
                                            except json.JSONDecodeError:
                                                logger.error(f"Failed to parse batch extraction JSON: {cleaned_content}")
                                        
                                        # 处理提取结果
                                        for item in extracted_items:
                                            if not isinstance(item, dict):
                                                continue
                                                
                                            # 验证/补全字段
                                            extractor_proc._validate_output(item)
                                            
                                            item.setdefault("fct_val_normal", 0)
                                            item.setdefault("reason_for_evidence", "")
                                            item.setdefault("source_content", chunk_result.text)
                                            
                                            # 确保 fct_name 存在
                                            if "fct_name" not in item or not item["fct_name"]:
                                                if len(factors_to_extract) == 1:
                                                    item["fct_name"] = factors_to_extract[0]
                                            
                                            extracted_data_list.append(item)
                                            
                                    except Exception as e:
                                        logger.error(f"Batch extraction failed: {e}", exc_info=True)
                    
                    # 如果有多个提取结果，合并它们
                    # 确定 fi 变量，优先使用 factors_to_extract[0]
                    fi_name = factors_to_extract[0] if factors_to_extract else "default"
                    
                    if extracted_data_list:
                        # 初始化最终提取数据对象
                        final_extracted_data = {
                            "fct_name": fi_name,  # 默认为存在动因因子
                            "fct_val_normal": "",
                            "reason_for_evidence": "",
                            
                            "multiple_factors": []
                        }
                        
                        # 合并所有提取数据
                        for idx, data in enumerate(extracted_data_list):
                            # 对于第一个因子，使用其值作为主要因子值
                            if idx == 0:
                                final_extracted_data["fct_val_normal"] = data.get("fct_val_normal", 1)
                                final_extracted_data["reason_for_evidence"] = data.get("reason_for_evidence", "")
                                final_extracted_data["fct_name"] = data.get("fct_name", "")
                                # 将第一个因子也添加到multiple_factors中
                                final_extracted_data["multiple_factors"].append({
                                    "fct_name": data.get("fct_name", "unknown"),
                                    "fct_val_normal": data.get("fct_val_normal", 1),
                                    "reason_for_evidence": data.get("reason_for_evidence", ""),
                                    "source_content": data.get("source_content", chunk_result.text)  # 优先使用大模型提取的source_content，没有则使用分片文本
                                })
                            else:
                                # 将后续因子添加到multiple_factors数组
                                final_extracted_data["multiple_factors"].append({
                                    "fct_name": data.get("fct_name", "unknown"),
                                    "fct_val_normal": data.get("fct_val_normal", 1),
                                    "reason_for_evidence": data.get("reason_for_evidence", ""),
                                    "source_content": data.get("source_content", chunk_result.text)  # 优先使用大模型提取的source_content，没有则使用分片文本
                                })
                        
                        # 保存合并后的提取数据
                        # 优先从第一个提取数据中获取source_content，没有则使用chunk文本
                        final_extracted_data["source_content"] = extracted_data_list[0].get("source_content", chunk_result.text)
                        chunk_result.metadata["extracted_attributes"] = final_extracted_data
                        
                        # 为第一个模板生成embedding（作为主要表示）
                        first_template_name = self.rule.knowledge_extraction.clause_types_map.get(
                            factor_informations_to_process[0] if factor_informations_to_process else "default", "default")
                        extractor_proc = self.llm_processors.get(first_template_name)
                        if extractor_proc:
                            enrichment_rule = extractor_proc.rule
                            synthetic_doc = self._create_synthetic_document_from_rule(
                                chunk_result.text, final_extracted_data, enrichment_rule
                            )
                            chunk_result.embedding = extractor_proc.get_embedding(synthetic_doc)
                    else:
                        # 未得到LLM提取结果时，仍按传入的factor_information生成多个因子占位，保证每因子一条证据记录
                        if factor_informations_to_process:
                            final_extracted_data = {
                                "fct_name": factor_informations_to_process[0],
                                "fct_val_normal": 0,
                                "reason_for_evidence": "",
                                "source_content": chunk_result.text,
                                "multiple_factors": []
                            }
                            for fi in factor_informations_to_process:
                                if isinstance(fi, str) and fi.lower() != 'none':
                                    final_extracted_data["multiple_factors"].append({
                                        "fct_name": fi,
                                        "fct_val_normal": 0,
                                        "reason_for_evidence": "",
                                        "source_content": chunk_result.text,
                                        "factor_type": "unknown"
                                    })
                            chunk_result.metadata["extracted_attributes"] = final_extracted_data
                        # 若无因子信息则不设置，后续将生成最少一条占位记录
                    
                    processed_chunks.append(chunk_result)

            intermediate_doc = DocumentProcessingResult(
                document_id=doc_id,
                doc_meta={"source_file_name": file_name, **(self.rule.product_metadata or {})},
                chunks=processed_chunks
            )

            if not preview_only:
                with CLog("Knowledge Fusion and Saving"):
                    # 确保提取的数据包含正确的clause_type信息，便于图谱构建
                    for chunk in intermediate_doc.chunks:
                        if "extracted_attributes" in chunk.metadata:
                            extracted_data = chunk.metadata["extracted_attributes"]
                            # 确保主数据中包含clause_type
                            if 'clause_type' not in extracted_data and "clause_type" in chunk.metadata:
                                extracted_data['clause_type'] = chunk.metadata["clause_type"]
                    
                    # 执行知识融合，将提取的数据转换为图谱结构
                    graph_data, vector_data = self.fusor.fuse(intermediate_doc)
                    
                    # 保存处理后的数据到数据库
                    self.db_ops.save_processed_data(
                        collection_name=self.rule.collection_name,
                        graph_data=graph_data,
                        vector_data=vector_data,
                        recreate_collection=self.rule.recreate_collection,
                        schema_config=self.rule.milvus_schema_config
                    )
            log.item_count = len(processed_chunks)
            return intermediate_doc

    def _process_document_legacy(self, file_name: str, content: str, structure: List[Dict[str, Any]], preview_only: bool) -> DocumentProcessingResult:
        with CLog("Legacy Document Processing", content_overview=f"File: {file_name}") as log:
            doc_id = f"doc_{uuid.uuid4()}"
            doc = Document(doc_id=doc_id, file_name=file_name, content=content, structure=structure)
            chunks = self.chunker.chunk(doc)

            processed_chunks: List[ChunkResult] = []
            for i, chunk_result in enumerate(chunks):
                with CLog(f"Chunk Processing {i+1}/{len(chunks)}", content_overview=f"ID: {chunk_result.chunk_id}"):
                    try:
                        # Vector and Graph enrichment (old way)
                        vector_json = self.vector_processor.process(chunk_result.text) if self.vector_processor else None
                        if vector_json:
                            vector_json["source_content"] = chunk_result.text  # 为legacy模式下的vector_data添加source_content字段
                        graph_json = self.graph_processor.process(chunk_result.text) if self.graph_processor else None
                        
                        graph_data_obj = None
                        if graph_json and graph_json.get("nodes"):
                            transformed_graph_json = self._transform_graph_json(graph_json)
                            graph_data_obj = GraphData(**transformed_graph_json)

                        embedding = None
                        if self.vector_processor and vector_json:
                            synthetic_doc = self._create_synthetic_document_from_rule(
                                chunk_result.text, vector_json, self.rule.vector_enrichment
                            )
                            # Use the vector_processor's own get_embedding method
                            embedding = self.vector_processor.get_embedding(synthetic_doc)
                        
                        chunk_result.embedding = embedding
                        chunk_result.vector_data = vector_json
                        chunk_result.graph_data = graph_data_obj
                        if graph_data_obj:
                            chunk_result.graph_entity_ids = [node.id for node in graph_data_obj.nodes]

                        processed_chunks.append(chunk_result)

                        if not preview_only:
                            self.db_ops.save_chunk(
                                collection_name=self.rule.collection_name,
                                chunk=chunk_result,
                                recreate_collection=self.rule.recreate_collection if i == 0 else False,
                                schema_config=self.rule.milvus_schema_config
                            )
                    except Exception as e:
                        if self.rule.error_handling == "stop":
                            raise
                        else:
                            logger.warning(f"Skipping chunk due to error: {e}")
                            continue

            result = DocumentProcessingResult(
                document_id=doc_id, doc_meta={"source_file_name": file_name}, chunks=processed_chunks
            )
            log.item_count = len(processed_chunks)
            return result

    def _transform_graph_json(self, graph_json: Dict[str, Any]) -> Dict[str, Any]:
        """
        Transforms the raw JSON from the LLM to match the GraphData Pydantic model.
        """
        transformed_nodes = []
        for node in graph_json.get("nodes", []):
            if "label" not in node:
                node["label"] = node.get("type", "Unknown")
            transformed_nodes.append(node)

        transformed_edges = []
        for edge in graph_json.get("edges", []):
            if "source" in edge:
                edge["source_id"] = edge.pop("source")
            if "target" in edge:
                edge["target_id"] = edge.pop("target")
            transformed_edges.append(edge)

        return {"nodes": transformed_nodes, "edges": transformed_edges}

    def _create_synthetic_document_from_rule(self, chunk_text: str, vector_data: Dict[str, Any], rule: Any) -> str:
        """Creates a synthetic document for embedding based on a specific VectorEnrichmentRule."""
        if not rule:
            return chunk_text

        if rule.vectorization_template:
            context = {**vector_data, "text": chunk_text}
            try:
                return rule.vectorization_template.format(**context)
            except KeyError as e:
                logger.warning(f"Template rendering failed for synthetic doc creation: {e}. Falling back to default.")
        
        if rule.vectorize_fields:
            parts = [f"{field}: {vector_data[field]}" for field in rule.vectorize_fields if field in vector_data]
            if "text" in rule.vectorize_fields:
                parts.append(f"原始文本: {chunk_text}")
            return "\n".join(parts)
        
        return chunk_text
