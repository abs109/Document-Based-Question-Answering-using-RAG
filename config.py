import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class EmbeddingConfig:
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384
    batch_size: int = 32


@dataclass(frozen=True)
class RerankerConfig:
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    batch_size: int = 16


@dataclass(frozen=True)
class OpenAIConfig:
    api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    model_name: str = "gpt-3.5-turbo"
    max_tokens: int = 512
    temperature: float = 0.7


@dataclass(frozen=True)
class ChunkingConfig:
    max_chunk_size: int = 1000
    min_chunk_size: int = 200
    overlap_sentences: int = 2


@dataclass(frozen=True)
class RetrievalConfig:
    initial_retrieval_k: int = 20
    rerank_top_k: int = 5
    similarity_threshold: float = 0.0


@dataclass
class RAGConfig:
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    reranker: RerankerConfig = field(default_factory=RerankerConfig)
    openai: OpenAIConfig = field(default_factory=OpenAIConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    
    index_dir: Path = field(default_factory=lambda: Path("./data/index"))
    documents_dir: Path = field(default_factory=lambda: Path("./data/documents"))
    
    def __post_init__(self):
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.documents_dir.mkdir(parents=True, exist_ok=True)


def get_config() -> RAGConfig:
    return RAGConfig()
