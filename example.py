import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config import get_config
from pipeline.indexing import IndexingPipeline
from pipeline.rag_pipeline import RAGPipeline


def main():
    
    config = get_config()
    
    print("=" * 60)
    print("RAG System Example")
    print("=" * 60)
    

    print("\n📄 Step 1: Indexing Documents")
    print("-" * 40)
    
    indexer = IndexingPipeline(config=config)
    
    docs_dir = config.documents_dir
    pdf_files = list(docs_dir.glob("*.pdf"))
    
    if pdf_files:
        print(f"Found {len(pdf_files)} PDF(s) in {docs_dir}")
        for pdf in pdf_files:
            indexer.index_pdf(pdf)
        indexer.save()
    else:
        if (config.index_dir / "index.faiss").exists():
            print(f"Loading existing index from {config.index_dir}")
            indexer.load()
        else:
            print(f"No PDFs found in {docs_dir}")
            print("Please add PDF files and run again.")
            print(f"\nTo add PDFs:")
            print(f"  1. Create folder: {docs_dir}")
            print(f"  2. Add your PDF files there")
            print(f"  3. Run this script again")
            return
    
    print(f"\n✅ Index ready with {indexer.vector_store.size} vectors")
    
    print("\n🔍 Step 2: Querying the RAG System")
    print("-" * 40)
    
    rag = RAGPipeline.from_index(config.index_dir, config)
    
    queries = [
        "What are the main topics covered in the documents?",
        "Can you summarize the key points?",
    ]
    
    for query in queries:
        print(f"\n❓ Question: {query}")
        print("-" * 40)
        
        result = rag.query(query)
        
        print(f"\n📝 Answer:\n{result['answer']}")
        
        if result['sources']:
            print(f"\n📚 Sources:")
            for src in result['sources']:
                print(f"  - {src['document']}, Page {src['page']}")
    

    print("\n" + "=" * 60)
    print("🎯 Interactive Mode (type 'quit' to exit)")
    print("=" * 60)
    
    while True:
        try:
            query = input("\n❓ Your question: ").strip()
            
            if query.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if not query:
                continue
            
            result = rag.query(query)
            
            print(f"\n📝 Answer:\n{result['answer']}")
            
            if result['sources']:
                print(f"\n📚 Sources:")
                for src in result['sources']:
                    print(f"  - {src['document']}, Page {src['page']}")
                    
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break


if __name__ == "__main__":
    main()
