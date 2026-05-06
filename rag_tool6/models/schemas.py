"""
schema.py

Defines the Pydantic models for rule-based processing and the data schemas for the pipeline.
"""
import re
import datetime
from pydantic import BaseModel, Field, model_validator
from typing import Dict, Any, List, Optional

# -----------------------------------------------------------------
# 1. Rule-Based Processing Schemas (Pydantic Models)
# These models define the structure for the user-provided processing rules.
# -----------------------------------------------------------------

class ChunkingRule(BaseModel):
    """Defines how a document should be split into chunks."""
    strategy: str = Field(
        "recursive",
        description="The chunking strategy to use (e.g., 'recursive', 'fixed', 'semantic', 'hierarchical_regex')."
    )
    params: Dict[str, Any] = Field(
        default_factory=lambda: {"chunk_size": 1000, "chunk_overlap": 100},
        description="Parameters for the chosen chunking strategy."
    )

class VectorEnrichmentRule(BaseModel):
    """Defines the instructions for extracting vector-oriented data."""
    prompt: str = Field(..., description="The LLM prompt to extract structured data for vector storage.")
    output_schema: Dict[str, Any] = Field(..., description="The JSON schema the LLM's output must conform to.")
    vectorize_fields: List[str] = Field([], description="A list of fields from the output_schema to be combined for embedding generation.")
    vectorization_template: Optional[str] = Field(None, description="Template for generating the synthetic document for vectorization. Uses {field_name} and {text} as placeholders.")

    @model_validator(mode='after')
    def validate_template_and_fields(self):
        """
        Validates the consistency between output_schema, vectorize_fields, and the vectorization_template.
        This uses the modern Pydantic V2 model_validator.
        """
        template = self.vectorization_template
        vectorize_fields = self.vectorize_fields
        output_schema = self.output_schema
        
        schema_keys = set(output_schema.get('properties', {}).keys())
        valid_source_fields = schema_keys | {'text'}

        # Validation 1: All fields in vectorize_fields must be defined in the output_schema or be 'text'.
        if not set(vectorize_fields).issubset(valid_source_fields):
            missing = set(vectorize_fields) - valid_source_fields
            raise ValueError(f'vectorize_fields 中的字段 {missing} 未在 output_schema 中定义，也不是 "text"')

        # Validation 2: If a template is provided, its placeholders must be valid.
        if template:
            placeholders = set(re.findall(r'\{(\w+)\}', template))
            if not placeholders.issubset(valid_source_fields):
                missing_placeholders = placeholders - valid_source_fields
                raise ValueError(f'模板中的占位符 {missing_placeholders} 未在 output_schema 中定义，也不是 "text"')
        
        return self

class GraphEnrichmentRule(BaseModel):
    """Defines the instructions for extracting graph-oriented data (nodes and edges)."""
    prompt: str = Field(..., description="The LLM prompt to extract entities and relations for the graph.")
    output_schema: Dict[str, Any] = Field(..., description="The JSON schema for the nodes and edges.")

class KnowledgeExtractionRule(BaseModel):
    """Defines rules for fine-grained, conditional knowledge extraction."""
    classification_prompt: Optional[str] = None
    clause_types_map: Optional[Dict[str, str]] = None
    global_extraction_prompt: Optional[str] = None
    extraction_templates: Dict[str, VectorEnrichmentRule]

class DBMappingRule(BaseModel):
    """Defines how extracted knowledge maps to graph and vector databases."""
    node_rules: Dict[str, Any]
    edge_rules: Dict[str, Any]
    vector_mapping: Dict[str, Any]

class ProcessingRule(BaseModel):
    """
    The main container for all processing rules. This object is passed to the pipeline
    to configure a specific document processing workflow. It supports both a simple legacy
    format and an advanced, fine-grained format.
    """
    rule_name: str = Field(..., description="A unique name for this processing rule.")
    domain: str = Field(..., description="The domain of the rule, used for disambiguating global entities (e.g., 'finance', 'tech').")
    collection_name: str = Field(..., description="The target collection name for data storage.")
    recreate_collection: bool = Field(False, description="Whether to delete and recreate the collection if it exists.")
    traceability: bool = Field(False, description="Enable traceability in the output.")
    error_handling: str = Field("skip", description="Error handling strategy ('skip' or 'stop').")
    milvus_schema_config: Optional[Dict[str, int]] = Field(None, description="Milvus schema configuration for array fields.")

    # --- Legacy Rule Fields (for backward compatibility) ---
    chunking: Optional[ChunkingRule] = Field(None, description="[Legacy] Single chunking rule.")
    vector_enrichment: Optional[VectorEnrichmentRule] = Field(None, description="[Legacy] Rule for vector data extraction.")
    graph_enrichment: Optional[GraphEnrichmentRule] = Field(None, description="[Legacy] Rule for graph data extraction.")

    # --- Advanced Rule Fields (for new architecture) ---
    product_metadata: Optional[Dict[str, Any]] = Field(None, description="Product-level metadata for context.")
    chunking_rules: Optional[List[ChunkingRule]] = Field(None, description="List of chunking rules to apply sequentially.")
    knowledge_extraction: Optional[KnowledgeExtractionRule] = Field(None, description="Rules for fine-grained knowledge extraction.")
    db_mapping: Optional[DBMappingRule] = Field(None, description="Rules for mapping extracted data to databases.")

# -----------------------------------------------------------------
# 2. Processing Result Schemas (Pydantic Models)
# These models define the structure of the data produced by the pipeline.
# -----------------------------------------------------------------

class GlobalEntity(BaseModel):
    """Represents a canonical entity in the global knowledge base."""
    global_entity_id: str = Field(..., description="Globally unique, human-readable ID for the entity.")
    entity_type: str = Field(..., description="The type of the entity (e.g., Product, Disease).")
    domain: str = Field(..., description="The domain or category of the entity, used for disambiguation (e.g., 'finance', 'tech').")
    canonical_name: str = Field(..., description="The standard, official name of the entity.")
    aliases: List[str] = Field(default_factory=list, description="A list of alternative names or synonyms.")
    properties: Dict[str, Any] = Field(default_factory=dict, description="Core attributes of the entity.")
    created_at: datetime.datetime = Field(default_factory=datetime.datetime.utcnow)
    updated_at: datetime.datetime = Field(default_factory=datetime.datetime.utcnow)

class SourceMetadata(BaseModel):
    """Detailed information about the origin and hierarchy of a piece of data."""
    file_name: str
    doc_name: Optional[str] = None
    doc_type: Optional[str] = None
    page_number: Optional[int] = None
    
    # New fields for robust hierarchy tracking
    title_path: Optional[str] = None  # e.g., "Chapter 1/Section 1.1/Article 1"
    chunkid_path: Optional[str] = None # e.g., "id_chapter1/id_section1/id_article1"
    level: Optional[int] = None
    level_name: Optional[str] = None
    title: Optional[str] = None

class Node(BaseModel):
    """Represents a node in the knowledge graph."""
    id: str
    type: str
    label: str
    properties: Dict[str, Any] = Field(default_factory=dict)
    source_metadata: Optional[SourceMetadata] = None

class Edge(BaseModel):
    """Represents an edge (relationship) between two nodes."""
    source_id: str
    target_id: str
    label: str
    properties: Dict[str, Any] = Field(default_factory=dict)
    source_metadata: Optional[SourceMetadata] = None

class GraphData(BaseModel):
    """Container for nodes and edges extracted from a chunk."""
    nodes: List[Node] = Field(default_factory=list)
    edges: List[Edge] = Field(default_factory=list)

class ChunkResult(BaseModel):
    """
    Represents the complete, processed output for a single chunk of text.
    Hierarchical and other processing information is stored in the metadata field.
    """
    chunk_id: str
    source_document_id: str
    text: str
    
    # Rich metadata field for storing structured, searchable information.
    metadata: Dict[str, Any] = Field(default_factory=dict)

    # Technical fields for data linking and vectorization
    embedding: Optional[List[float]] = None
    source_metadata: Optional[SourceMetadata] = None
    vector_data: Optional[Dict[str, Any]] = None
    graph_data: Optional[GraphData] = None
    graph_entity_ids: List[str] = Field(default_factory=list)
    vector_store_id: Optional[str] = None
    insertion_date: Optional[datetime.datetime] = None  # Timestamp for insertion

class DocumentProcessingResult(BaseModel):
    """Represents the final output for a fully processed document."""
    document_id: str
    doc_meta: Dict[str, Any]
    chunks: List[ChunkResult]


# -----------------------------------------------------------------
# 3. JSON Schemas (for validation reference)
# -----------------------------------------------------------------

VECTOR_SCHEMA = {
    "description": "Schema for a single vector embedding record.",
    "type": "object",
    "properties": {
        "vector_id": {"type": "string", "format": "uuid"},
        "slice_id": {"type": "string", "format": "uuid"},
        "embedding": {"type": "array", "items": {"type": "number"}},
        "text": {"type": "string"},
        "attributes": {
            "type": "object",
            "properties": {
                "doc_name": {"type": "string"},
                "doc_type": {"type": "string", "enum": ["法规", "合同", "论文", "通用"]},
                "chunk_level": {"type": "string", "enum": ["chapter", "article", "sentence", "custom"]},
                "chunk_position": {"type": "string"},
                "language": {"type": "string"},
                "domain": {"type": "string"},
                "version": {"type": "string"},
                "status": {"type": "string", "enum": ["现行", "失效", "草案"]}
            }
        },
        "metadata": {
            "type": "object",
            "properties": {
                "tags": {"type": "array", "items": {"type": "string"}},
                "created_at": {"type": "string", "format": "date-time"},
                "source": {
                    "type": "object",
                    "properties": {
                        "file_name": {"type": "string"},
                        "page_number": {"type": "integer"},
                        "position_path": {"type": "string"}
                    }
                },
                "custom": {"type": "object"}
            }
        }
    },
    "required": ["vector_id", "slice_id", "embedding", "text"]
}

NODE_SCHEMA = {
    "description": "Schema for a single node in the knowledge graph.",
    "type": "object",
    "properties": {
        "node_id": {"type": "string", "format": "uuid"},
        "slice_id": {"type": "string", "format": "uuid"},
        "node_type": {"type": "string", "enum": ["entity", "event", "concept", "document", "custom"]},
        "labels": {"type": "array", "items": {"type": "string"}},
        "properties": {"type": "object"},
        "source": {
            "type": "object",
            "properties": {
                "doc_name": {"type": "string"},
                "position": {"type": "string"},
                "page": {"type": "integer"}
            }
        }
    },
    "required": ["node_id", "slice_id", "node_type", "labels", "properties"]
}

EDGE_SCHEMA = {
    "description": "Schema for a single edge (relationship) in the knowledge graph.",
    "type": "object",
    "properties": {
        "edge_id": {"type": "string", "format": "uuid"},
        "from_node": {"type": "string", "format": "uuid"},
        "to_node": {"type": "string", "format": "uuid"},
        "relation_type": {"type": "string", "enum": ["约束", "引用", "派生", "冲突", "custom"]},
        "properties": {"type": "object"},
        "source": {
            "type": "object",
            "properties": {
                "doc_name": {"type": "string"},
                "position": {"type": "string"},
                "slice_id": {"type": "string", "format": "uuid"}
            }
        }
    },
    "required": ["edge_id", "from_node", "to_node", "relation_type"]
}

GRAPH_SCHEMA_CONFIG = {
  "node_schema": {
    "entity": {"required_props": ["name"], "optional_props": ["role", "domain"]},
    "event": {"required_props": ["name", "time"], "optional_props": ["location", "actors"]},
    "document": {"required_props": ["title"], "optional_props": ["version", "status"]},
    "concept": {"required_props": ["name"], "optional_props": ["definition"]}
  },
  "relation_schema": {
    "约束": {"required_props": [], "optional_props": ["description"]},
    "引用": {"required_props": ["source_doc", "target_doc"], "optional_props": []},
    "派生": {"required_props": [], "optional_props": ["description"]},
    "冲突": {"required_props": ["reason"], "optional_props": []}
  }
}
