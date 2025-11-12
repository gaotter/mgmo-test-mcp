"""
Main RAG pipeline orchestration
"""
import argparse
import sys
from pathlib import Path
from typing import List, Dict, Any
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / "src"))

from src.ingestion import load_documents_from_folder, get_document_stats
from src.chunking import chunk_documents, get_chunk_stats
from src.embedding import EmbeddingService
from src.storage import VectorDatabase
from src.retrieval import RetrievalService, format_retrieval_results
from src.evaluation import RAGEvaluator, run_simple_evaluation
import config


def build_knowledge_base(documents_folder: str = None, 
                        save_path: str = None,
                        force_rebuild: bool = False) -> VectorDatabase:
    """
    Build the knowledge base by running steps 1-4 of the RAG pipeline
    
    Args:
        documents_folder: Path to documents folder
        save_path: Path to save the vector database
        force_rebuild: Whether to rebuild even if database exists
        
    Returns:
        VectorDatabase instance
    """
    if documents_folder is None:
        documents_folder = config.DOCUMENTS_FOLDER
    if save_path is None:
        save_path = config.VECTOR_DB_FILE
    
    print("=" * 60)
    print("BUILDING KNOWLEDGE BASE")
    print("=" * 60)
    
    # Check if database already exists
    if Path(save_path).exists() and not force_rebuild:
        print(f"Loading existing database from {save_path}")
        vector_db = VectorDatabase(load_from_file=str(save_path))
        print(f"Database loaded with {len(vector_db.chunks)} chunks")
        return vector_db
    
    # Step 1: Ingestion
    print("\n1. INGESTION STEP")
    print("-" * 30)
    documents = load_documents_from_folder(documents_folder)
    
    if not documents:
        print("No documents found! Please add documents to the documents/ folder.")
        return VectorDatabase()
    
    doc_stats = get_document_stats(documents)
    print(f"Document statistics: {doc_stats}")
    
    # Step 2: Chunking
    print("\n2. CHUNKING STEP")
    print("-" * 30)
    chunks = chunk_documents(documents)
    
    if not chunks:
        print("No chunks created!")
        return VectorDatabase()
    
    chunk_stats = get_chunk_stats(chunks)
    print(f"Chunk statistics: {chunk_stats}")
    
    # Step 3: Embedding
    print("\n3. EMBEDDING STEP")
    print("-" * 30)
    try:
        embedding_service = EmbeddingService()
        print(f"Using {embedding_service.provider} provider with model: {embedding_service.model}")
        embeddings = embedding_service.create_embeddings_for_chunks(chunks)
        
        if not embeddings:
            print("Failed to create embeddings!")
            return VectorDatabase()
            
        print(f"Created {len(embeddings)} embeddings")
        
    except Exception as e:
        print(f"Error creating embeddings: {str(e)}")
        print("Please check your OpenAI API key and configuration.")
        return VectorDatabase()
    
    # Step 4: Storage
    print("\n4. STORAGE STEP")
    print("-" * 30)
    vector_db = VectorDatabase()
    vector_db.add_embeddings(embeddings, chunks)
    
    # Save to file
    vector_db.save_to_file(save_path)
    
    # Print final statistics
    db_stats = vector_db.get_stats()
    print(f"Database statistics: {db_stats}")
    
    print("\n" + "=" * 60)
    print("KNOWLEDGE BASE BUILD COMPLETE")
    print("=" * 60)
    
    return vector_db


def query_knowledge_base(query: str, 
                        vector_db_path: str = None,
                        top_k: int = None,
                        enable_reranking: bool = True) -> str:
    """
    Query the knowledge base (steps 5-6 of the RAG pipeline)
    
    Args:
        query: User query string
        vector_db_path: Path to the vector database
        top_k: Number of results to return
        enable_reranking: Whether to enable re-ranking
        
    Returns:
        Formatted results string
    """
    if vector_db_path is None:
        vector_db_path = config.VECTOR_DB_FILE
    if top_k is None:
        top_k = config.DEFAULT_TOP_K
    
    print("=" * 60)
    print("QUERYING KNOWLEDGE BASE")
    print("=" * 60)
    print(f"Query: {query}")
    print(f"Top K: {top_k}")
    print(f"Re-ranking: {enable_reranking}")
    print()
    
    # Load database
    if not Path(vector_db_path).exists():
        return "Error: Vector database not found. Please build the knowledge base first."
    
    try:
        vector_db = VectorDatabase(load_from_file=str(vector_db_path))
        embedding_service = EmbeddingService()
        retrieval_service = RetrievalService(vector_db, embedding_service)
        
        # Step 5: Retrieval
        print("5. RETRIEVAL STEP")
        print("-" * 30)
        results = retrieval_service.retrieve_relevant_chunks(
            query, top_k, enable_reranking=enable_reranking
        )
        
        if not results:
            return "No relevant results found for your query."
        
        print(f"Retrieved {len(results)} relevant chunks")
        
        # Step 6: Format results (evaluation happens here conceptually)
        print("\n6. FORMATTING RESULTS")
        print("-" * 30)
        formatted_results = format_retrieval_results(results, include_metadata=False)
        
        print("\n" + "=" * 60)
        print("QUERY COMPLETE")
        print("=" * 60)
        
        return formatted_results
        
    except Exception as e:
        return f"Error querying knowledge base: {str(e)}"


def run_evaluation(vector_db_path: str = None, 
                  test_queries: List[str] = None) -> Dict[str, Any]:
    """
    Run evaluation on the RAG system
    
    Args:
        vector_db_path: Path to the vector database
        test_queries: List of test queries
        
    Returns:
        Evaluation results
    """
    if vector_db_path is None:
        vector_db_path = config.VECTOR_DB_FILE
    
    print("=" * 60)
    print("RUNNING EVALUATION")
    print("=" * 60)
    
    # Load database and services
    if not Path(vector_db_path).exists():
        print("Error: Vector database not found. Please build the knowledge base first.")
        return {}
    
    try:
        vector_db = VectorDatabase(load_from_file=str(vector_db_path))
        embedding_service = EmbeddingService()
        retrieval_service = RetrievalService(vector_db, embedding_service)
        
        # Run simple evaluation
        results = run_simple_evaluation(retrieval_service)
        
        # If test queries provided, also benchmark speed
        if test_queries:
            print("\nRunning speed benchmark...")
            evaluator = RAGEvaluator(retrieval_service)
            speed_results = evaluator.benchmark_retrieval_speed(test_queries)
            results["speed_benchmark"] = speed_results
        
        print("Evaluation complete!")
        return results
        
    except Exception as e:
        print(f"Error during evaluation: {str(e)}")
        return {"error": str(e)}


def interactive_mode():
    """Run interactive query mode"""
    print("\n" + "=" * 60)
    print("INTERACTIVE MODE")
    print("=" * 60)
    print("Type your queries (or 'quit' to exit):")
    
    while True:
        try:
            query = input("\nQuery> ").strip()
            
            if query.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if not query:
                continue
            
            results = query_knowledge_base(query)
            print("\nResults:")
            print(results)
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {str(e)}")


def main():
    """Main CLI interface"""
    parser = argparse.ArgumentParser(description="RAG Pipeline CLI")
    
    # Action arguments
    parser.add_argument("--build", action="store_true", 
                       help="Build the knowledge base")
    parser.add_argument("--query", type=str,
                       help="Query the knowledge base")
    parser.add_argument("--interactive", action="store_true",
                       help="Run in interactive mode")
    parser.add_argument("--evaluate", action="store_true",
                       help="Run evaluation")
    
    # Configuration arguments
    parser.add_argument("--documents-folder", type=str, default=None,
                       help="Path to documents folder")
    parser.add_argument("--top-k", type=int, default=None,
                       help="Number of results to return")
    parser.add_argument("--force-rebuild", action="store_true",
                       help="Force rebuild of knowledge base")
    parser.add_argument("--no-rerank", action="store_true",
                       help="Disable re-ranking")
    parser.add_argument("--provider", type=str, choices=["openai", "ollama"],
                       help="Embedding provider (overrides config)")
    
    args = parser.parse_args()
    
    # Ensure data directory exists
    config.DATA_FOLDER.mkdir(parents=True, exist_ok=True)
    
    try:
        if args.build:
            build_knowledge_base(
                documents_folder=args.documents_folder,
                force_rebuild=args.force_rebuild
            )
        
        elif args.query:
            results = query_knowledge_base(
                query=args.query,
                top_k=args.top_k,
                enable_reranking=not args.no_rerank
            )
            print(results)
        
        elif args.interactive:
            interactive_mode()
        
        elif args.evaluate:
            results = run_evaluation()
            print("\nEvaluation Results:")
            for key, value in results.items():
                if key != "individual_results":
                    print(f"{key}: {value}")
        
        else:
            # Default behavior: show help and offer to build if no database exists
            if not config.VECTOR_DB_FILE.exists():
                print("No knowledge base found.")
                print("Use --build to create one, or --help for more options.")
            else:
                print("Knowledge base exists.")
                print("Use --query, --interactive, --evaluate, or --help for options.")
    
    except Exception as e:
        print(f"Error: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()