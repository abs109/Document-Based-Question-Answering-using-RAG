import json
import faiss
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Dict
from dataclasses import asdict

from core.chunker import Chunk


class VectorStore:
    
    def __init__(self, embedding_dim: int = 384):
        self.embedding_dim = embedding_dim
        
        self.index = faiss.IndexFlatIP(embedding_dim)
        
        self.chunks: List[Dict] = []
    
    @property
    def size(self) -> int:
        return self.index.ntotal
    
    def add(
        self,
        embeddings: np.ndarray,
        chunks: List[Chunk]
    ) -> None:
        if len(embeddings) != len(chunks):
            raise ValueError(
                f"Mismatch: {len(embeddings)} embeddings vs {len(chunks)} chunks"
            )
        
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)
        
        
        embeddings = embeddings.astype(np.float32)
        
      
        self.index.add(embeddings)
        
      
        for chunk in chunks:
            if isinstance(chunk, Chunk):
                self.chunks.append(chunk.to_dict())
            else:
                self.chunks.append(chunk)
    
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 20,
        threshold: float = 0.0
    ) -> List[Dict]:
       
        if self.size == 0:
            return []
        
        
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        query_embedding = query_embedding.astype(np.float32)
        
       
        scores, indices = self.index.search(query_embedding, min(top_k, self.size))
        
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:  
                continue
            if score < threshold:
                continue
                
            result = self.chunks[idx].copy()
            result["similarity_score"] = float(score)
            results.append(result)
        
        return results
    
    def save(self, directory: str | Path) -> None:
       
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        
       
        index_path = directory / "index.faiss"
        faiss.write_index(self.index, str(index_path))
        
       
        metadata_path = directory / "metadata.json"
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump({
                "embedding_dim": self.embedding_dim,
                "chunks": self.chunks
            }, f, indent=2)
        
        print(f"Saved {self.size} vectors to {directory}")
    
    def load(self, directory: str | Path) -> None:
        directory = Path(directory)
        
        index_path = directory / "index.faiss"
        metadata_path = directory / "metadata.json"
        
        if not index_path.exists():
            raise FileNotFoundError(f"Index not found: {index_path}")
        if not metadata_path.exists():
            raise FileNotFoundError(f"Metadata not found: {metadata_path}")
        
        # Load FAISS index
        self.index = faiss.read_index(str(index_path))
        
        # Load metadata
        with open(metadata_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        self.embedding_dim = data["embedding_dim"]
        self.chunks = data["chunks"]
        
        print(f"Loaded {self.size} vectors from {directory}")
    
    @classmethod
    def from_disk(cls, directory: str | Path) -> "VectorStore":
       
        store = cls()
        store.load(directory)
        return store
    
    def clear(self) -> None:
        """Clear all vectors and metadata."""
        self.index = faiss.IndexFlatIP(self.embedding_dim)
        self.chunks = []
    
    def delete_by_document(self, document_name: str) -> int:
       
        chunks_to_keep = []
        chunks_to_delete = 0
        
        for chunk in self.chunks:
            if isinstance(chunk, dict):
                doc_name = chunk.get('document_name', '')
            else:
                doc_name = getattr(chunk, 'document_name', '')
            
            if doc_name == document_name:
                chunks_to_delete += 1
            else:
                chunks_to_keep.append(chunk)
        
        if chunks_to_delete == 0:
            return 0
        
        
        self.chunks = chunks_to_keep
        
       
        if len(chunks_to_keep) == 0:
            self.index = faiss.IndexFlatIP(self.embedding_dim)
        else:
            
            temp_index = faiss.IndexFlatIP(self.embedding_dim)
            
            self.index = temp_index
        
        return chunks_to_delete
