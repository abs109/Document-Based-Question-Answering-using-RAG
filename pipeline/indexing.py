from pathlib import Path
from typing import List, Optional, Union

from config import get_config, RAGConfig
from core.pdf_parser import PDFParser
from core.chunker import SemanticChunker, Chunk
from core.vector_store import VectorStore
from models.embedder import Embedder


class IndexingPipeline:

    
    def __init__(
        self,
        config: Optional[RAGConfig] = None,
        pdf_parser: Optional[PDFParser] = None,
        chunker: Optional[SemanticChunker] = None,
        embedder: Optional[Embedder] = None,
        vector_store: Optional[VectorStore] = None
    ):

        self.config = config or get_config()

        self.pdf_parser = pdf_parser or PDFParser()
        
        self.chunker = chunker or SemanticChunker(
            max_chunk_size=self.config.chunking.max_chunk_size,
            min_chunk_size=self.config.chunking.min_chunk_size,
            overlap_sentences=self.config.chunking.overlap_sentences
        )
        
        self.embedder = embedder or Embedder(
            model_name=self.config.embedding.model_name,
            batch_size=self.config.embedding.batch_size
        )
        
        self.vector_store = vector_store or VectorStore(
            embedding_dim=self.config.embedding.embedding_dim
        )

        self.indexed_documents: List[str] = []
    
    def index_pdf(self, pdf_path: Union[str, Path]) -> int:

        pdf_path = Path(pdf_path)
        print(f"Indexing: {pdf_path.name}")
        
        # Step 1: Parse PDF
        pages = self.pdf_parser.parse(pdf_path)
        print(f"  Parsed {len(pages)} pages")
        
        # Step 2: Chunk pages
        chunks = self.chunker.chunk_pages(pages)
        print(f"  Created {len(chunks)} chunks")
        
        if not chunks:
            print("  Warning: No chunks created")
            return 0
        
        # Step 3: Generate embeddings
        texts = [chunk.text for chunk in chunks]
        embeddings = self.embedder.encode_documents(texts, show_progress=False)
        print(f"  Generated {len(embeddings)} embeddings")
        
        # Step 4: Add to vector store
        self.vector_store.add(embeddings, chunks)
        
        # Track indexed document
        self.indexed_documents.append(str(pdf_path))
        
        print(f"  Indexed successfully! Total vectors: {self.vector_store.size}")
        return len(chunks)
    
    def index_directory(self, directory: Union[str, Path]) -> int:

        directory = Path(directory)
        pdf_files = list(directory.glob("*.pdf"))
        
        if not pdf_files:
            print(f"No PDF files found in {directory}")
            return 0
        
        print(f"Found {len(pdf_files)} PDF files")
        
        total_chunks = 0
        for pdf_path in pdf_files:
            try:
                chunks = self.index_pdf(pdf_path)
                total_chunks += chunks
            except Exception as e:
                print(f"Error indexing {pdf_path}: {e}")
                continue
        
        return total_chunks
    
    def save(self, directory: Optional[Union[str, Path]] = None) -> None:

        save_dir = Path(directory) if directory else self.config.index_dir
        self.vector_store.save(save_dir)
    
    def load(self, directory: Optional[Union[str, Path]] = None) -> None:

        load_dir = Path(directory) if directory else self.config.index_dir
        self.vector_store.load(load_dir)
    
    def clear(self) -> None:
        self.vector_store.clear()
        self.indexed_documents = []
        self.chunker.reset_counter()
        print("Index cleared")
    
    @property
    def stats(self) -> dict:
        return {
            "total_vectors": self.vector_store.size,
            "indexed_documents": len(self.indexed_documents),
            "document_names": self.indexed_documents
        }
