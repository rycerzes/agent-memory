import os
from typing import Any, Dict, Optional
from enum import Enum
from pydantic import BaseModel, Field

home_dir = os.path.expanduser("~")
memory_dir = os.environ.get("MEMORY_DIR") or os.path.join(home_dir, ".memory")


class MemoryType(Enum):
    SEMANTIC = "semantic_memory"
    EPISODIC = "episodic_memory"
    PROCEDURAL = "procedural_memory"


class MemoryItem(BaseModel):
    id: str = Field(..., description="The unique identifier for the text data")
    memory: str = Field(
        ..., description="The memory deduced from the text data"
    )  # TODO After prompt changes from platform, update this
    hash: Optional[str] = Field(None, description="The hash of the memory")
    # The metadata value can be anything and not just string. Fix it
    metadata: Optional[Dict[str, Any]] = Field(
        None, description="Additional metadata for the text data"
    )
    score: Optional[float] = Field(
        None, description="The score associated with the text data"
    )
    created_at: Optional[str] = Field(
        None, description="The timestamp when the memory was created"
    )
    updated_at: Optional[str] = Field(
        None, description="The timestamp when the memory was updated"
    )


class VectorStoreConfig(BaseModel):
    """Configuration for ChromaDB vector store."""
    
    collection_name: str = Field(
        default="memories",
        description="Name of the collection in vector store"
    )
    distance_metric: str = Field(
        default="cosine",
        description="Distance metric for similarity search"
    )
    persist_directory: str = Field(
        default="./chroma_db",
        description="Directory to persist ChromaDB data"
    )
    url: Optional[str] = Field(
        default_factory=lambda: os.environ.get("CHROMADB_URL"),
        description="ChromaDB server URL (if using server mode)"
    )


class LlmConfig(BaseModel):
    """Configuration for LiteLLM client."""
    
    model: str = Field(
        default_factory=lambda: os.environ.get("DEFAULT_MODEL", "gpt-4o-mini"),
        description="Model name for the LLM"
    )
    temperature: float = Field(
        default_factory=lambda: float(os.environ.get("TEMPERATURE", "0.1")),
        description="Temperature for LLM responses"
    )
    max_tokens: int = Field(
        default_factory=lambda: int(os.environ.get("MAX_TOKENS", "2000")),
        description="Maximum tokens for LLM responses"
    )
    top_p: float = Field(
        default_factory=lambda: float(os.environ.get("TOP_P", "0.1")),
        description="Top-p sampling parameter"
    )
    api_key: Optional[str] = Field(
        default_factory=lambda: os.environ.get("API_KEY"),
        description="API key for the LLM service"
    )
    openai_base_url: Optional[str] = Field(
        default_factory=lambda: os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        description="Base URL for OpenAI-compatible API"
    )


class EmbedderConfig(BaseModel):
    """Configuration for Gemini embedder."""
    
    model: str = Field(
        default="gemini-embedding-001",
        description="Embedding model name"
    )
    embedding_dims: int = Field(
        default=768,
        description="Dimension of embedding vectors"
    )
    api_key: Optional[str] = Field(
        default_factory=lambda: os.environ.get("GOOGLE_API_KEY"),
        description="Google API key for Gemini embeddings"
    )


class GraphStoreConfig(BaseModel):
    """Configuration for Neo4j graph store."""
    
    uri: str = Field(
        default_factory=lambda: os.environ.get("NEO4J_URI", "bolt://localhost:7687"),
        description="Neo4j connection URI"
    )
    username: str = Field(
        default_factory=lambda: os.environ.get("NEO4J_USERNAME", "neo4j"),
        description="Neo4j username"
    )
    password: str = Field(
        default_factory=lambda: os.environ.get("NEO4J_PASSWORD", "pass"),
        description="Neo4j password"
    )
    database: str = Field(
        default_factory=lambda: os.environ.get("NEO4J_DATABASE", "neo4j"),
        description="Neo4j database name"
    )


class DatabaseConfig(BaseModel):
    """Configuration for PostgreSQL database."""
    
    url: Optional[str] = Field(
        default_factory=lambda: os.environ.get("DATABASE_URL"),
        description="PostgreSQL connection URL"
    )


class MemoryConfig(BaseModel):
    """Main configuration for the memory system."""
    
    vector_store: VectorStoreConfig = Field(
        description="Configuration for the vector store",
        default_factory=VectorStoreConfig,
    )
    llm: LlmConfig = Field(
        description="Configuration for the language model",
        default_factory=LlmConfig,
    )
    embedder: EmbedderConfig = Field(
        description="Configuration for the embedding model",
        default_factory=EmbedderConfig,
    )
    graph_store: GraphStoreConfig = Field(
        description="Configuration for the graph store",
        default_factory=GraphStoreConfig,
    )
    database: DatabaseConfig = Field(
        description="Configuration for the database",
        default_factory=DatabaseConfig,
    )
    history_db_path: str = Field(
        description="Path to the history database",
        default=os.path.join(memory_dir, "history.db"),
    )
    version: str = Field(
        description="The version of the API",
        default="v1.1",
    )
    custom_fact_extraction_prompt: Optional[str] = Field(
        description="Custom prompt for the fact extraction",
        default=None,
    )
    custom_update_memory_prompt: Optional[str] = Field(
        description="Custom prompt for the update memory",
        default=None,
    )
