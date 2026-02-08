from typing import List, Union
import numpy as np
from sentence_transformers import SentenceTransformer


class Embedder:
   
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        batch_size: int = 32,
        device: str = None
    ):

        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device
        self._model = None
    
    @property
    def model(self) -> SentenceTransformer:

        if self._model is None:
            self._model = SentenceTransformer(
                self.model_name,
                device=self.device
            )
        return self._model
    
    @property
    def embedding_dim(self) -> int:

        return self.model.get_sentence_embedding_dimension()
    
    def encode(
        self,
        texts: Union[str, List[str]],
        normalize: bool = True,
        show_progress: bool = False
    ) -> np.ndarray:

        if isinstance(texts, str):
            texts = [texts]
        
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=normalize,
            show_progress_bar=show_progress,
            convert_to_numpy=True
        )
        
        return embeddings
    
    def encode_query(self, query: str) -> np.ndarray:

        return self.encode(query, normalize=True)[0]
    
    def encode_documents(
        self,
        documents: List[str],
        show_progress: bool = True
    ) -> np.ndarray:

        return self.encode(
            documents,
            normalize=True,
            show_progress=show_progress
        )
