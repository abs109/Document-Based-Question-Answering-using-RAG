import re
from dataclasses import dataclass
from typing import List, Optional
from core.pdf_parser import PageContent


@dataclass
class Chunk:
    text: str
    chunk_id: str              
    document_name: str        
    page_number: int           
    start_char: int            
    end_char: int              
    
    def to_dict(self) -> dict:
        """Serialize for storage."""
        return {
            "text": self.text,
            "chunk_id": self.chunk_id,
            "document_name": self.document_name,
            "page_number": self.page_number,
            "start_char": self.start_char,
            "end_char": self.end_char
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> "Chunk":
        return cls(**data)


class SemanticChunker:
    
    SENTENCE_PATTERN = re.compile(
        r'(?<=[.!?])\s+(?=[A-Z])|'
        r'(?<=[.!?])\s*\n'
    )
    
    def __init__(
        self,
        max_chunk_size: int = 1000,
        min_chunk_size: int = 200,
        overlap_sentences: int = 2
    ):
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size
        self.overlap_sentences = overlap_sentences
        self._chunk_counter = 0
    
    def _split_into_sentences(self, text: str) -> List[str]:
        sentences = self.SENTENCE_PATTERN.split(text)
        return [s.strip() for s in sentences if s.strip()]
    
    def _generate_chunk_id(self, doc_name: str, page_num: int) -> str:
        self._chunk_counter += 1
        safe_name = re.sub(r'[^\w]', '_', doc_name)
        return f"{safe_name}_p{page_num}_c{self._chunk_counter}"
    
    def chunk_text(
        self,
        text: str,
        document_name: str,
        page_number: int
    ) -> List[Chunk]:
        sentences = self._split_into_sentences(text)
        
        if not sentences:
            return []
        
        chunks: List[Chunk] = []
        current_sentences: List[str] = []
        current_length = 0
        char_offset = 0
        
        for i, sentence in enumerate(sentences):
            sentence_length = len(sentence)
            
            if current_length + sentence_length > self.max_chunk_size and current_sentences:
                chunk_text = ' '.join(current_sentences)
                
                if len(chunk_text) >= self.min_chunk_size:
                    chunks.append(Chunk(
                        text=chunk_text,
                        chunk_id=self._generate_chunk_id(document_name, page_number),
                        document_name=document_name,
                        page_number=page_number,
                        start_char=char_offset,
                        end_char=char_offset + len(chunk_text)
                    ))

                overlap_start = max(0, len(current_sentences) - self.overlap_sentences)
                overlap_sentences = current_sentences[overlap_start:]
                
                char_offset += len(chunk_text) - len(' '.join(overlap_sentences))
                
               
                current_sentences = overlap_sentences
                current_length = sum(len(s) for s in current_sentences)
            
         
            current_sentences.append(sentence)
            current_length += sentence_length
        
        
        if current_sentences:
            chunk_text = ' '.join(current_sentences)
            if len(chunk_text) >= self.min_chunk_size or not chunks:
                chunks.append(Chunk(
                    text=chunk_text,
                    chunk_id=self._generate_chunk_id(document_name, page_number),
                    document_name=document_name,
                    page_number=page_number,
                    start_char=char_offset,
                    end_char=char_offset + len(chunk_text)
                ))
            elif chunks:
                last_chunk = chunks[-1]
                merged_text = last_chunk.text + ' ' + chunk_text
                chunks[-1] = Chunk(
                    text=merged_text,
                    chunk_id=last_chunk.chunk_id,
                    document_name=document_name,
                    page_number=page_number,
                    start_char=last_chunk.start_char,
                    end_char=last_chunk.start_char + len(merged_text)
                )
        
        return chunks
    
    def chunk_pages(self, pages: List[PageContent]) -> List[Chunk]:
        all_chunks: List[Chunk] = []
        
        for page in pages:
            chunks = self.chunk_text(
                text=page.text,
                document_name=page.document_name,
                page_number=page.page_number
            )
            all_chunks.extend(chunks)
        
        return all_chunks
    
    def reset_counter(self):
        self._chunk_counter = 0
