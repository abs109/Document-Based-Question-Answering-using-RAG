import pdfplumber
from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class PageContent:
    text: str
    page_number: int
    document_name: str
    document_path: str


class PDFParser:
    
    def parse(self, pdf_path: str | Path) -> List[PageContent]:
        pdf_path = Path(pdf_path)
        
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
        
        if pdf_path.suffix.lower() != '.pdf':
            raise ValueError(f"File is not a PDF: {pdf_path}")
        
        pages: List[PageContent] = []
        
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages, start=1):
                    text = page.extract_text() or ""
                    
                if text.strip():
                    pages.append(PageContent(
                        text=text,
                        page_number=page_num,
                        document_name=pdf_path.name,
                        document_path=str(pdf_path.absolute())
                    ))
                        
        except Exception as e:
            raise ValueError(f"Failed to parse PDF {pdf_path}: {str(e)}")
        
        return pages
    
    def _clean_text(self, text: str) -> str:
        import re
        text = re.sub(r'[ \t]+', ' ', text)
        text = re.sub(r'\n{3,}', '\n\n', text)
        return text.strip()
    
    def parse_multiple(self, pdf_paths: List[str | Path]) -> List[PageContent]:
        all_pages: List[PageContent] = []
        
        for path in pdf_paths:
            try:
                pages = self.parse(path)
                all_pages.extend(pages)
            except Exception as e:
                print(f"Warning: Failed to parse {path}: {e}")
                continue
                
        return all_pages
