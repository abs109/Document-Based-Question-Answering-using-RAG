from typing import List, Optional
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(
        ...,
        description="The question to answer",
        min_length=1,
        max_length=1000,
        examples=["What is machine learning?"]
    )
    use_reranker: bool = Field(
        default=True,
        description="Whether to use cross-encoder reranking"
    )
    include_chunks: bool = Field(
        default=False,
        description="Whether to include full chunk text in response"
    )
    previous_answer: Optional[str] = Field(
        default=None,
        description="Previous answer for context (follow-up questions)"
    )


class IndexRequest(BaseModel):
    pdf_path: str = Field(
        ...,
        description="Path to the PDF file to index",
        examples=["./data/documents/resume.pdf"]
    )


class Source(BaseModel):
    document: str = Field(..., description="Document filename")
    page: int = Field(..., description="Page number (1-indexed)")


class ChunkDetail(BaseModel):
    text: str
    document_name: str
    page_number: int
    similarity_score: Optional[float] = None
    rerank_score: Optional[float] = None


class QueryResponse(BaseModel):
    answer: str = Field(..., description="Generated answer")
    sources: List[Source] = Field(
        default_factory=list,
        description="List of source citations"
    )
    chunks: Optional[List[ChunkDetail]] = Field(
        default=None,
        description="Retrieved chunks (if requested)"
    )


class IndexResponse(BaseModel):
    success: bool
    message: str
    chunks_indexed: int = Field(default=0, description="Number of chunks added")
    total_vectors: int = Field(default=0, description="Total vectors in index")


class HealthResponse(BaseModel):
    status: str = Field(default="healthy")
    index_loaded: bool
    total_vectors: int
    models_loaded: dict


class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
