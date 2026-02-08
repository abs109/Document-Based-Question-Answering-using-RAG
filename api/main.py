import os
import sys
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import shutil
import json
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import get_config
from api.schemas import (
    QueryRequest, QueryResponse,
    IndexRequest, IndexResponse,
    HealthResponse, ErrorResponse,
    Source, ChunkDetail
)
from pipeline.indexing import IndexingPipeline
from pipeline.rag_pipeline import RAGPipeline
from core.vector_store import VectorStore
from core.retriever import Retriever
from models.embedder import Embedder
from models.reranker import Reranker
from models.generator import Generator

class AppState:
    def __init__(self):
        self.config = get_config()
        self.indexing_pipeline: Optional[IndexingPipeline] = None
        self.rag_pipeline: Optional[RAGPipeline] = None
        self.embedder: Optional[Embedder] = None
        self.reranker: Optional[Reranker] = None
        self.generator: Optional[Generator] = None
        self.vector_store: Optional[VectorStore] = None
        self.is_ready = False
        self.faq_cache = []  # FAQ cache storage
        self.cache_file = Path(__file__).parent.parent / "data" / "faq_cache.json"
        self.query_count = 0  # Track total queries
        self._load_cache()
    
    def _load_cache(self):
        if self.cache_file.exists():
            try:
                with open(self.cache_file, 'r') as f:
                    self.faq_cache = json.load(f)
            except:
                self.faq_cache = []
    
    def _save_cache(self):
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cache_file, 'w') as f:
            json.dump(self.faq_cache, f, indent=2)
    
    def add_to_cache(self, question: str, answer: str):
        if any(item['question'].lower() == question.lower() for item in self.faq_cache):
            return
        self.faq_cache.insert(0, {
            'question': question,
            'answer': answer,
            'timestamp': datetime.now().isoformat()
        })
        self.faq_cache = self.faq_cache[:25]
        self._save_cache()
        self.faq_cache = []  # FAQ cache storage
        self.cache_file = Path(__file__).parent.parent / "data" / "faq_cache.json"
        self._load_cache()


app_state = AppState()

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Starting RAG API server...")
    
    config = app_state.config
    
    print("Loading embedding model...")
    app_state.embedder = Embedder(
        model_name=config.embedding.model_name,
        batch_size=config.embedding.batch_size
    )
    
    print("Loading reranker model...")
    app_state.reranker = Reranker(
        model_name=config.reranker.model_name,
        batch_size=config.reranker.batch_size
    )
    
    print("Initializing OpenAI client...")
    try:
        app_state.generator = Generator(
            model_name=config.openai.model_name,
            max_tokens=config.openai.max_tokens,
            temperature=config.openai.temperature
        )
    except ValueError as e:
        print(f"Warning: Generator not initialized: {e}")
    
    app_state.vector_store = VectorStore(
        embedding_dim=config.embedding.embedding_dim
    )
    
    index_path = config.index_dir
    if (index_path / "index.faiss").exists():
        print(f"Loading existing index from {index_path}...")
        app_state.vector_store.load(index_path)
    
    app_state.indexing_pipeline = IndexingPipeline(
        config=config,
        embedder=app_state.embedder,
        vector_store=app_state.vector_store
    )
    
    if app_state.vector_store.size > 0 and app_state.generator:
        retriever = Retriever(
            vector_store=app_state.vector_store,
            embedder=app_state.embedder,
            reranker=app_state.reranker,
            initial_k=config.retrieval.initial_retrieval_k,
            final_k=config.retrieval.rerank_top_k
        )
        app_state.rag_pipeline = RAGPipeline(
            retriever=retriever,
            generator=app_state.generator,
            config=config
        )
    
    app_state.is_ready = True
    print(f"RAG API ready! Index contains {app_state.vector_store.size} vectors.")
    
    yield
    
    print("Shutting down RAG API server...")


app = FastAPI(
    title="RAG System API",
    description="Production-quality Retrieval-Augmented Generation API",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def serve_frontend():
    frontend_path = Path(__file__).parent.parent / "frontend.html"
    if frontend_path.exists():
        return FileResponse(frontend_path)
    return {"message": "RAG API Server - Frontend not found"}

@app.get("/health", response_model=HealthResponse)
async def health_check():

    return HealthResponse(
        status="healthy" if app_state.is_ready else "starting",
        index_loaded=app_state.vector_store is not None and app_state.vector_store.size > 0,
        total_vectors=app_state.vector_store.size if app_state.vector_store else 0,
        models_loaded={
            "embedder": app_state.embedder is not None,
            "reranker": app_state.reranker is not None,
            "generator": app_state.generator is not None
        }
    )


@app.post("/index", response_model=IndexResponse)
async def index_document(request: IndexRequest):

    if not app_state.indexing_pipeline:
        raise HTTPException(status_code=503, detail="Indexing pipeline not initialized")
    
    pdf_path = Path(request.pdf_path)
    
    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail=f"PDF not found: {pdf_path}")
    
    try:
        chunks_added = app_state.indexing_pipeline.index_pdf(pdf_path)
        
        app_state.indexing_pipeline.save()
        
        if app_state.generator:
            retriever = Retriever(
                vector_store=app_state.vector_store,
                embedder=app_state.embedder,
                reranker=app_state.reranker,
                initial_k=app_state.config.retrieval.initial_retrieval_k,
                final_k=app_state.config.retrieval.rerank_top_k
            )
            app_state.rag_pipeline = RAGPipeline(
                retriever=retriever,
                generator=app_state.generator,
                config=app_state.config
            )
        
        return IndexResponse(
            success=True,
            message=f"Successfully indexed {pdf_path.name}",
            chunks_indexed=chunks_added,
            total_vectors=app_state.vector_store.size
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):

    if not app_state.rag_pipeline:
        raise HTTPException(
            status_code=503,
            detail="RAG pipeline not ready. Please index some documents first."
        )
    
    try:
        app_state.query_count += 1
        
        result = app_state.rag_pipeline.query(
            question=request.question,
            use_reranker=request.use_reranker,
            include_chunks=request.include_chunks
        )
        
        sources = [
            Source(document=s["document"], page=s["page"])
            for s in result.get("sources", [])
        ]
        
        chunks = None
        if request.include_chunks and result.get("chunks"):
            chunks = [
                ChunkDetail(
                    text=c.get("text", ""),
                    document_name=c.get("document_name", ""),
                    page_number=c.get("page_number", 0),
                    similarity_score=c.get("similarity_score"),
                    rerank_score=c.get("rerank_score")
                )
                for c in result["chunks"]
            ]
        
        return QueryResponse(
            answer=result["answer"],
            sources=sources,
            chunks=chunks
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):

    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    
    if not app_state.indexing_pipeline:
        raise HTTPException(status_code=503, detail="Indexing pipeline not initialized")
    
    try:
        upload_dir = Path(__file__).parent.parent / "data" / "documents"
        upload_dir.mkdir(parents=True, exist_ok=True)
        pdf_path = upload_dir / file.filename
        
        with open(pdf_path, 'wb') as f:
            content = await file.read()
            f.write(content)
        
        chunks_added = app_state.indexing_pipeline.index_pdf(pdf_path)
        app_state.indexing_pipeline.save()
        
        if app_state.generator:
            retriever = Retriever(
                vector_store=app_state.vector_store,
                embedder=app_state.embedder,
                reranker=app_state.reranker,
                initial_k=app_state.config.retrieval.initial_retrieval_k,
                final_k=app_state.config.retrieval.rerank_top_k
            )
            app_state.rag_pipeline = RAGPipeline(
                retriever=retriever,
                generator=app_state.generator,
                config=app_state.config
            )
        
        return {
            "success": True,
            "message": f"Successfully indexed {file.filename}",
            "chunks_indexed": chunks_added,
            "total_vectors": app_state.vector_store.size
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/documents")
async def get_documents():
    if not app_state.vector_store:
        raise HTTPException(status_code=503, detail="Vector store not initialized")
    
    try:
        docs = set()
        for chunk in app_state.vector_store.chunks:
            if isinstance(chunk, dict):
                docs.add(chunk.get('document_name', 'Unknown'))
            else:
                docs.add(chunk.document_name)
        
        return {"documents": sorted(list(docs))}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/documents/{doc_name}")
async def delete_document(doc_name: str):
    if not app_state.vector_store:
        raise HTTPException(status_code=503, detail="Vector store not initialized")
    
    try:
        chunks_removed = app_state.vector_store.delete_by_document(doc_name)
        app_state.indexing_pipeline.save()
        
        if app_state.rag_pipeline and app_state.vector_store.size > 0:
            retriever = Retriever(
                vector_store=app_state.vector_store,
                embedder=app_state.embedder,
                reranker=app_state.reranker,
                initial_k=app_state.config.retrieval.initial_retrieval_k,
                final_k=app_state.config.retrieval.rerank_top_k
            )
            app_state.rag_pipeline = RAGPipeline(
                retriever=retriever,
                generator=app_state.generator,
                config=app_state.config
            )
        
        return {
            "success": True,
            "message": f"Deleted {doc_name}",
            "chunks_removed": chunks_removed,
            "total_vectors": app_state.vector_store.size
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/cache")
async def get_cache():

    return {"cache": app_state.faq_cache}


@app.post("/cache")
async def cache_qa(data: dict):

    question = data.get('question')
    answer = data.get('answer')
    
    if not question or not answer:
        raise HTTPException(status_code=400, detail="Missing question or answer")
    
    app_state.add_to_cache(question, answer)
    return {"success": True, "message": "Q&A cached"}


@app.delete("/cache")
async def delete_cache():

    app_state.faq_cache = []
    app_state._save_cache()
    return {"success": True, "message": "Cache cleared"}

@app.get("/metrics")
async def get_metrics():

    cost_per_query = 0.001
    estimated_cost = app_state.query_count * cost_per_query
    
    return {
        "total_queries": app_state.query_count,
        "estimated_cost": estimated_cost,
        "cached_count": len(app_state.faq_cache),
        "cost_per_query": cost_per_query
    }


@app.get("/stats")
async def get_stats():

    if not app_state.indexing_pipeline:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    return app_state.indexing_pipeline.stats


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True 
    )
