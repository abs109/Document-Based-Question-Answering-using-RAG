# � Document Intelligence Engine with RAG

A document Q&A system that lets you upload PDF documents and ask questions about them. Uses semantic search to find relevant chunks, reranks them for accuracy, and generates answers using GPT-3.5. Features include real-time indexing, FAQ caching, cost tracking, document management, and a clean web interface.

✨ **Features**
- 🔍 Semantic Search - FAISS vector similarity search over document chunks
- 🎯 Smart Ranking - Two-stage retrieval with cross-encoder reranking for precise answers
- 📖 Source Citations - Every answer includes document references and page numbers
- 💰 Cost Effective - Indexing is FREE, queries cost only ~$0.001 each
- 🎨 Modern UI - Beautiful dark theme with smooth animations and responsive design
- ⚡ Production Ready - FastAPI backend with full REST API
- 📤 **PDF Upload** - Upload multiple PDFs via web interface (instant indexing)
- 🗑️ **Document Management** - Delete documents from index and storage
- 💾 **FAQ Caching** - Cache up to 25 Q&A pairs for instant retrieval (zero cost)
- 📊 **Metrics Dashboard** - Track total queries, estimated costs, and cached responses
- 📋 **Follow-up Questions** - Ask follow-ups with previous answer context
- 📋 **Copy Button** - One-click copy answers to clipboard
- 🎯 **Collapsible UI** - Clean, organized sections that expand/collapse smoothly

🛠️ **Tech Stack**
- **Backend**: Python, FastAPI, FAISS, sentence-transformers, OpenAI API
- **Frontend**: HTML5, CSS3, JavaScript (Vanilla)
- **Vector Search**: FAISS with IndexFlatIP (exact similarity)
- **Embedding Model**: sentence-transformers/all-MiniLM-L6-v2 (384-dim)
- **Reranker**: cross-encoder/ms-marco-MiniLM-L-6-v2
- **LLM**: OpenAI GPT-3.5-turbo

---

## 🏗️ Project Structure
```
RAG Project/
├── config.py                      # Configuration (centralized settings)
├── example.py                     # Demo & indexing script
├── frontend.html                  # Web interface
├── README.md                      # This file
├── requirements.txt               # Python dependencies
│
├── api/                           # FastAPI backend
│   ├── main.py                   # Server & endpoints
│   └── schemas.py                # Request/response models
│
├── core/                          # Core RAG logic
│   ├── pdf_parser.py             # PDF extraction
│   ├── chunker.py                # Semantic text chunking
│   ├── vector_store.py           # FAISS indexing
│   └── retriever.py              # Two-stage retrieval
│
├── models/                        # AI models wrapper
│   ├── embedder.py               # Text embeddings
│   ├── reranker.py               # Cross-encoder ranking
│   └── generator.py              # OpenAI integration
│
├── pipeline/                      # High-level pipelines
│   ├── indexing.py               # Document indexing
│   └── rag_pipeline.py           # Q&A orchestration
│
├── data/                          # Data storage
│   ├── documents/                # Your PDFs go here
│   └── index/                    # FAISS index (auto-created)
│
└── evaluation/                    # Metrics
    └── metrics.py
```

---

## 🤖 How RAG Works

### **Indexing Pipeline**
```
Your PDFs
    ↓
PDF Parser (pdfplumber) → Extract text page-by-page
    ↓
Semantic Chunker → Split at sentence boundaries (~1000 chars)
    ↓
Embedder (sentence-transformers) → Convert to 384-dim vectors
    ↓
FAISS Index → Store vectors for fast similarity search
```