import os
from typing import List, Dict, Optional
from openai import OpenAI
from dotenv import load_dotenv

# Ensure environment variables are loaded
load_dotenv()


class Generator:

    SYSTEM_PROMPT = """You are a helpful assistant that answers questions based ONLY on the provided context.

RULES:
1. Only use information from the provided context to answer
2. If the context doesn't contain enough information, say "I don't have enough information to answer this question based on the provided documents."
3. When citing information, mention the source document and page number
4. Be concise and direct in your answers
5. Do not make up or infer information not explicitly stated in the context"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "gpt-3.5-turbo",
        max_tokens: int = 512,
        temperature: float = 0.7
    ):

        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "OpenAI API key not found. Set OPENAI_API_KEY environment variable "
                "or pass api_key parameter."
            )
        
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.client = OpenAI(api_key=self.api_key)
    
    def _format_context(self, chunks: List[Dict]) -> str:

        context_parts = []
        
        for i, chunk in enumerate(chunks, 1):
            doc_name = chunk.get("document_name", "Unknown")
            page_num = chunk.get("page_number", "?")
            text = chunk.get("text", "")
            
            context_parts.append(
                f"[Source {i}: {doc_name}, Page {page_num}]\n{text}"
            )
        
        return "\n\n---\n\n".join(context_parts)
    
    def _build_prompt(self, query: str, context: str) -> str:

        return f"""Context:
{context}

---

Question: {query}

Please answer the question based only on the context provided above. Include citations to the source documents when possible."""
    
    def generate(
        self,
        query: str,
        chunks: List[Dict],
        stream: bool = False
    ) -> str:
        if not chunks:
            return "I don't have any relevant documents to answer this question."
        
        context = self._format_context(chunks)
        user_prompt = self._build_prompt(query, context)
        
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt}
                ],
                max_tokens=self.max_tokens,
                temperature=self.temperature
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            return f"Error generating response: {str(e)}"
    
    def generate_with_sources(
        self,
        query: str,
        chunks: List[Dict]
    ) -> Dict:

        answer = self.generate(query, chunks)
        
        sources = [
            {
                "document": chunk.get("document_name", "Unknown"),
                "page": chunk.get("page_number", "?"),
                "snippet": chunk.get("text", "")[:200] + "..."
            }
            for chunk in chunks
        ]
        
        return {
            "answer": answer,
            "sources": sources
        }
