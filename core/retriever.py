from typing import List, Dict, Optional
import numpy as np

from core.vector_store import VectorStore
from models.embedder import Embedder
from models.reranker import Reranker


class Retriever:
    def __init__(
        self,
        vector_store: VectorStore,
        embedder: Embedder,
        reranker: Optional[Reranker] = None,
        initial_k: int = 20,
        final_k: int = 5
    ):
     
        self.vector_store = vector_store
        self.embedder = embedder
        self.reranker = reranker
        self.initial_k = initial_k
        self.final_k = final_k
    
    def retrieve(
        self,
        query: str,
        use_reranker: bool = True,
        return_scores: bool = True
    ) -> List[Dict]:
        query_embedding = self.embedder.encode_query(query)
        
        candidates = self.vector_store.search(
            query_embedding,
            top_k=self.initial_k
        )
        
        if not candidates:
            return []
        
        
        if use_reranker and self.reranker is not None:
            results = self.reranker.rerank_with_metadata(
                query=query,
                documents=candidates,
                text_key="text",
                top_k=self.final_k
            )
        else:
           
            results = candidates[:self.final_k]
        
        return results
    
    def retrieve_with_context(
        self,
        query: str,
        use_reranker: bool = True
    ) -> Dict:
    
        chunks = self.retrieve(query, use_reranker=use_reranker)
        
        # Format context for LLM
        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            doc = chunk.get("document_name", "Unknown")
            page = chunk.get("page_number", "?")
            text = chunk.get("text", "")
            context_parts.append(f"[{i}. {doc}, p.{page}]\n{text}")
        
        return {
            "chunks": chunks,
            "context": "\n\n".join(context_parts),
            "num_results": len(chunks)
        }
    
    def batch_retrieve(
        self,
        queries: List[str],
        use_reranker: bool = True
    ) -> List[List[Dict]]:
        return [
            self.retrieve(query, use_reranker=use_reranker)
            for query in queries
        ]
