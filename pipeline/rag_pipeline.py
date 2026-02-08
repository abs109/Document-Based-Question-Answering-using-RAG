from typing import Dict, List, Optional
from pathlib import Path

from config import get_config, RAGConfig
from core.vector_store import VectorStore
from core.retriever import Retriever
from models.embedder import Embedder
from models.reranker import Reranker
from models.generator import Generator


class RAGPipeline:

    
    def __init__(
        self,
        retriever: Retriever,
        generator: Generator,
        config: Optional[RAGConfig] = None
    ):

        self.retriever = retriever
        self.generator = generator
        self.config = config or get_config()
    
    @classmethod
    def from_index(
        cls,
        index_dir: str | Path,
        config: Optional[RAGConfig] = None
    ) -> "RAGPipeline":
        config = config or get_config()
        

        vector_store = VectorStore.from_disk(index_dir)
        

        embedder = Embedder(
            model_name=config.embedding.model_name,
            batch_size=config.embedding.batch_size
        )
        
        reranker = Reranker(
            model_name=config.reranker.model_name,
            batch_size=config.reranker.batch_size
        )

        retriever = Retriever(
            vector_store=vector_store,
            embedder=embedder,
            reranker=reranker,
            initial_k=config.retrieval.initial_retrieval_k,
            final_k=config.retrieval.rerank_top_k
        )

        generator = Generator(
            api_key=config.openai.api_key,
            model_name=config.openai.model_name,
            max_tokens=config.openai.max_tokens,
            temperature=config.openai.temperature
        )
        
        return cls(retriever, generator, config)
    
    def query(
        self,
        question: str,
        use_reranker: bool = True,
        include_chunks: bool = False
    ) -> Dict:

        chunks = self.retriever.retrieve(
            query=question,
            use_reranker=use_reranker
        )
        
        if not chunks:
            return {
                "answer": "I couldn't find any relevant information to answer your question.",
                "sources": [],
                "chunks": [] if include_chunks else None
            }

        result = self.generator.generate_with_sources(question, chunks)

        response = {
            "answer": result["answer"],
            "sources": [
                {
                    "document": src["document"],
                    "page": src["page"]
                }
                for src in result["sources"]
            ]
        }
        
        if include_chunks:
            response["chunks"] = chunks
        
        return response
    
    def query_with_debug(self, question: str) -> Dict:

        import time

        start = time.time()
        chunks = self.retriever.retrieve(question, use_reranker=True)
        retrieval_time = time.time() - start

        start = time.time()
        result = self.generator.generate_with_sources(question, chunks)
        generation_time = time.time() - start
        
        return {
            "answer": result["answer"],
            "sources": result["sources"],
            "debug": {
                "num_chunks_retrieved": len(chunks),
                "retrieval_time_ms": round(retrieval_time * 1000, 2),
                "generation_time_ms": round(generation_time * 1000, 2),
                "chunks": [
                    {
                        "text": c.get("text", "")[:200] + "...",
                        "document": c.get("document_name"),
                        "page": c.get("page_number"),
                        "similarity": c.get("similarity_score"),
                        "rerank_score": c.get("rerank_score")
                    }
                    for c in chunks
                ]
            }
        }
    
    def batch_query(
        self,
        questions: List[str],
        use_reranker: bool = True
    ) -> List[Dict]:

        return [
            self.query(q, use_reranker=use_reranker)
            for q in questions
        ]
