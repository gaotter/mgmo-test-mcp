# RAG Pipeline Implementation Plan

## Overview
This document outlines the implementation plan for a simple local RAG (Retrieval-Augmented Generation) pipeline in Python with clearly defined functions for each step. The design prioritizes modularity and readability, allowing easy replacement of components with more sophisticated approaches later.

## Project Structure
```
Rag/
├── documents/              # Folder for input documents
├── data/                  # Folder for storing vector database
├── src/
│   ├── __init__.py
│   ├── ingestion.py       # Document ingestion
│   ├── chunking.py        # Text chunking
│   ├── embedding.py       # OpenAI embeddings
│   ├── storage.py         # In-memory vector database
│   ├── retrieval.py       # Query retrieval and re-ranking
│   └── evaluation.py      # Evaluation functions
├── main.py                # Main pipeline orchestration
├── config.py              # Configuration settings
├── requirements.txt       # Dependencies
├── .env.example           # Environment variables template
└── README.md              # Documentation
```

## Implementation Details

### 1. Ingestion Step (`src/ingestion.py`)
**Purpose**: Read files from a dedicated folder (later replaceable with AWS S3)
- Read files from `documents/` folder
- Support common formats (txt, md, pdf)
- Return structured document objects with metadata
- Handle different file encodings
- Error handling for corrupted files

**Key Functions**:
- `load_documents_from_folder(folder_path)` → List[Document]
- `load_single_document(file_path)` → Document

### 2. Chunking Step (`src/chunking.py`)
**Purpose**: Split documents into manageable chunks
**Approach**: Simple sentence-based chunking with overlap (easy to replace later)
- Configurable chunk size (default: 500 tokens)
- Configurable overlap (default: 50 tokens)
- Preserve document metadata in each chunk
- Handle edge cases (very long sentences, short documents)

**Key Functions**:
- `chunk_document(document, chunk_size=500, overlap=50)` → List[Chunk]
- `chunk_documents(documents, chunk_size=500, overlap=50)` → List[Chunk]

### 3. Embedding Step (`src/embedding.py`)
**Purpose**: Create vector embeddings using OpenAI
- Use OpenAI's `text-embedding-3-small` model (cost-effective)
- Batch processing for API efficiency
- Handle API rate limits with exponential backoff
- Cache embeddings to avoid re-computation

**Key Functions**:
- `create_embeddings(texts)` → List[np.ndarray]
- `create_embedding_batch(text_batch)` → List[np.ndarray]

### 4. Storage Step (`src/storage.py`)
**Purpose**: In-memory vector database with JSON persistence
- Store embeddings with associated metadata and text
- Save/load functionality for persistence
- Support for incremental updates
- Efficient search indexing

**Key Functions**:
- `VectorDatabase` class with methods:
  - `add_embeddings(embeddings, chunks)` → None
  - `save_to_file(filepath)` → None
  - `load_from_file(filepath)` → None
  - `search(query_embedding, top_k=5)` → List[SearchResult]

### 5. Retrieval Step (`src/retrieval.py`)
**Purpose**: Query the knowledge base and retrieve relevant information
- Cosine similarity search between query and stored embeddings
- Configurable top-k results
- Re-ranking function (placeholder for now, easily replaceable)
- Result scoring and metadata preservation

**Key Functions**:
- `retrieve_relevant_chunks(query, vector_db, top_k=5)` → List[RetrievalResult]
- `rerank_results(results, query)` → List[RetrievalResult] (placeholder)
- `calculate_cosine_similarity(vec1, vec2)` → float

### 6. Evaluation Step (`src/evaluation.py`)
**Purpose**: Evaluate retrieval quality and system performance
- Simple relevance scoring
- Query-response evaluation metrics
- Performance benchmarking
- Expandable framework for sophisticated metrics

**Key Functions**:
- `evaluate_retrieval(queries, expected_results, actual_results)` → Dict
- `calculate_precision_recall(expected, actual)` → Tuple[float, float]
- `benchmark_retrieval_speed(queries, vector_db)` → Dict

### 7. Main Pipeline (`main.py`)
**Purpose**: Orchestrate the entire pipeline
- `build_knowledge_base()`: Execute steps 1-4 (ingestion → chunking → embedding → storage)
- `query_knowledge_base(query)`: Execute steps 5-6 (retrieval → evaluation)
- Command-line interface for easy testing
- Configuration management

**Key Functions**:
- `build_knowledge_base(documents_folder="documents")` → VectorDatabase
- `query_knowledge_base(query, vector_db, top_k=5)` → List[RetrievalResult]
- `main()` → CLI interface

## Configuration (`config.py`)
Centralized configuration for easy modification:
- OpenAI API settings
- Chunking parameters
- Embedding model selection
- Storage paths
- Retrieval parameters

## Dependencies (`requirements.txt`)
```
openai>=1.0.0
numpy
nltk
python-dotenv
PyPDF2
tiktoken
```

## Usage Workflow

### Phase 1: Knowledge Base Creation
```python
# Run steps 1-4 to build the knowledge base
python main.py --build --documents-folder documents
```

### Phase 2: Query and Retrieval
```python
# Query the knowledge base (steps 5-6)
python main.py --query "Your question here"
```

### Phase 3: Evaluation
```python
# Run evaluation on test queries
python main.py --evaluate --test-queries test_queries.json
```

## Future Enhancement Points

Each component is designed to be easily replaceable:

1. **Ingestion**: Replace folder reading with AWS S3, Azure Blob Storage, or database connections
2. **Chunking**: Upgrade to semantic chunking, recursive splitting, or LLM-based chunking
3. **Embeddings**: Switch to local models (sentence-transformers), domain-specific models, or fine-tuned embeddings
4. **Storage**: Replace with Pinecone, Weaviate, Qdrant, or other vector databases
5. **Retrieval**: Add hybrid search, dense+sparse retrieval, or advanced re-ranking models
6. **Evaluation**: Implement LLM-based evaluation, human feedback loops, or domain-specific metrics

## Next Steps
1. Create project structure and base files
2. Implement each component following the modular design
3. Create sample documents for testing
4. Test the complete pipeline
5. Document usage examples and API references