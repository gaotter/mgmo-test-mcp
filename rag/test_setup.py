"""
Simple test script to verify the RAG pipeline setup
Run this script to test if everything is working correctly
"""
import os
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

def test_imports():
    """Test if all modules can be imported"""
    print("Testing imports...")
    
    try:
        # Test basic imports first
        import numpy as np
        print("✓ NumPy imported successfully")
        
        # Test our modules
        from src import Document, Chunk, SearchResult, RetrievalResult
        print("✓ Data models imported successfully")
        
        from src.ingestion import load_documents_from_folder
        print("✓ Ingestion module imported successfully")
        
        from src.chunking import chunk_documents
        print("✓ Chunking module imported successfully")
        
        from src.storage import VectorDatabase
        print("✓ Storage module imported successfully")
        
        # Test optional dependencies
        try:
            from src.embedding import EmbeddingService
            print("✓ Embedding module imported successfully")
        except ImportError as e:
            print(f"⚠ Embedding module import failed: {e}")
            print("  Make sure OpenAI package is installed and API key is set")
        
        try:
            from src.retrieval import RetrievalService
            print("✓ Retrieval module imported successfully")
        except ImportError as e:
            print(f"⚠ Retrieval module import failed: {e}")
        
        try:
            from src.evaluation import RAGEvaluator
            print("✓ Evaluation module imported successfully")
        except ImportError as e:
            print(f"⚠ Evaluation module import failed: {e}")
        
        return True
        
    except ImportError as e:
        print(f"❌ Import failed: {e}")
        return False


def test_basic_functionality():
    """Test basic functionality without external APIs"""
    print("\nTesting basic functionality...")
    
    try:
        # Test document loading
        from src.ingestion import load_documents_from_folder
        documents = load_documents_from_folder("documents")
        
        if documents:
            print(f"✓ Found {len(documents)} documents")
            
            # Test chunking
            from src.chunking import chunk_documents
            chunks = chunk_documents(documents)
            print(f"✓ Created {len(chunks)} chunks")
            
            # Test vector database
            from src.storage import VectorDatabase
            vector_db = VectorDatabase()
            print("✓ Vector database created successfully")
            
            return True
        else:
            print("⚠ No documents found in documents/ folder")
            print("  Add some documents to test the full pipeline")
            return False
            
    except Exception as e:
        print(f"❌ Functionality test failed: {e}")
        return False


def test_environment():
    """Test environment setup"""
    print("\nTesting environment...")
    
    # Check if .env file exists
    env_file = Path(".env")
    if env_file.exists():
        print("✓ .env file found")
    else:
        print("⚠ .env file not found")
        print("  Copy .env.example to .env and add your OpenAI API key")
    
    # Check embedding provider configuration
    from dotenv import load_dotenv
    load_dotenv()
    
    provider = os.getenv("EMBEDDING_PROVIDER", "openai")
    print(f"✓ Embedding provider set to: {provider}")
    
    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if api_key:
            print("✓ OpenAI API key found in environment")
        else:
            print("⚠ OpenAI API key not found")
            print("  Set OPENAI_API_KEY in your .env file")
    
    elif provider == "ollama":
        ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        print(f"✓ Ollama URL configured: {ollama_url}")
        
        # Test Ollama connection
        try:
            import requests
            response = requests.get(f"{ollama_url}/api/tags", timeout=5)
            if response.status_code == 200:
                print("✓ Ollama server is running")
                models = response.json().get("models", [])
                if models:
                    model_names = [m.get("name", "") for m in models]
                    print(f"✓ Available models: {model_names}")
                else:
                    print("⚠ No models installed in Ollama")
                    print("  Install a model: ollama pull nomic-embed-text")
            else:
                print("⚠ Ollama server responded with error")
        except Exception as e:
            print("⚠ Cannot connect to Ollama server")
            print("  Make sure Ollama is running: ollama serve")
            print("  Or change EMBEDDING_PROVIDER to 'openai' in .env")
    
    # Check directories
    docs_dir = Path("documents")
    data_dir = Path("data")
    
    if docs_dir.exists():
        print(f"✓ Documents directory exists with {len(list(docs_dir.glob('*')))} files")
    else:
        print("⚠ Documents directory not found")
        
    if data_dir.exists():
        print("✓ Data directory exists")
    else:
        print("⚠ Data directory will be created when needed")


def main():
    """Run all tests"""
    print("=" * 60)
    print("RAG PIPELINE SETUP TEST")
    print("=" * 60)
    
    # Test environment
    test_environment()
    
    # Test imports
    imports_ok = test_imports()
    
    # Test basic functionality
    if imports_ok:
        functionality_ok = test_basic_functionality()
    else:
        functionality_ok = False
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    if imports_ok and functionality_ok:
        print("✅ All tests passed! Your RAG pipeline is ready to use.")
        print("\nNext steps:")
        print("1. Add documents to the documents/ folder")
        print("2. Set your OpenAI API key in .env file")
        print("3. Run: python main.py --build")
        print("4. Run: python main.py --query 'your question'")
    elif imports_ok:
        print("⚠ Basic setup OK, but add documents and API key to use full features")
    else:
        print("❌ Setup incomplete. Please install missing dependencies:")
        print("pip install -r requirements.txt")


if __name__ == "__main__":
    main()