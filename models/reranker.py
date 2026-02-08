from typing import List, Tuple
import numpy as np
from sentence_transformers import CrossEncoder


class Reranker:
   
    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        batch_size: int = 16,
        device: str = None
    ):
 
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device
        self._model = None  # Lazy loading
    
    @property
    def model(self) -> CrossEncoder:
        if self._model is None:
            self._model = CrossEncoder(
                self.model_name,
                max_length=512,
                device=self.device
            )
        return self._model
    
    def score(self, query: str, documents: List[str]) -> np.ndarray:

        if not documents:
            return np.array([])
        
        # Create query-document pairs
        pairs = [[query, doc] for doc in documents]
        
        # Score all pairs
        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False
        )
        
        return np.array(scores)
    
    def rerank(
        self,
        query: str,
        documents: List[str],
        top_k: int = 5
    ) -> List[Tuple[int, str, float]]:

        if not documents:
            return []
        
        scores = self.score(query, documents)
        
        # Get indices sorted by score (descending)
        sorted_indices = np.argsort(scores)[::-1][:top_k]
        
        results = [
            (int(idx), documents[idx], float(scores[idx]))
            for idx in sorted_indices
        ]
        
        return results
    
    def rerank_with_metadata(
        self,
        query: str,
        documents: List[dict],
        text_key: str = "text",
        top_k: int = 5
    ) -> List[dict]:

        if not documents:
            return []
        
        texts = [doc[text_key] for doc in documents]
        scores = self.score(query, texts)

        for doc, score in zip(documents, scores):
            doc["rerank_score"] = float(score)
        
  
        sorted_docs = sorted(
            documents,
            key=lambda x: x["rerank_score"],
            reverse=True
        )
        
        return sorted_docs[:top_k]
