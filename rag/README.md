# RAG Pipeline

A simple, modular Retrieval-Augmented Generation (RAG) pipeline implemented in Python. This project is designed with clean separation of concerns and easily replaceable components, making it perfect for learning RAG concepts and gradually upgrading to more sophisticated approaches.

## Features

- **Modular Design**: Each component (ingestion, chunking, embedding, storage, retrieval, evaluation) is cleanly separated
- **Easy Configuration**: Centralized configuration for all parameters
- **Multiple File Types**: Support for TXT, MD, and PDF files
- **OpenAI Integration**: Uses OpenAI embeddings out of the box
- **In-Memory Vector DB**: Simple JSON-based persistence (easily replaceable)
- **CLI Interface**: Command-line tools for building and querying
- **Evaluation Framework**: Built-in evaluation metrics and benchmarking
- **Interactive Mode**: Chat-like interface for testing queries

## Project Structure

```
Rag/
├── documents/              # Place your documents here
├── data/                  # Vector database storage
├── src/
│   ├── __init__.py        # Data models (Document, Chunk, etc.)
│   ├── ingestion.py       # Document loading and processing
│   ├── chunking.py        # Text chunking strategies
│   ├── embedding.py       # OpenAI embedding service
│   ├── storage.py         # In-memory vector database
│   ├── retrieval.py       # Query processing and re-ranking
│   └── evaluation.py      # Evaluation metrics and benchmarking
├── main.py                # Main CLI application
├── config.py              # Configuration settings
├── requirements.txt       # Python dependencies
├── .env.example          # Environment variables template
├── PLAN.md               # Implementation plan
└── README.md             # This file
```

## Quick Start

### 1. Installation

```bash
# Clone or download the project
cd Rag

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
cp .env.example .env
# Edit .env and configure your embedding provider (see below)
```

### 2. Choose Your Embedding Provider

#### Option A: OpenAI (Cloud-based, Requires API Key)
Edit `.env` file:
```bash
EMBEDDING_PROVIDER=openai
OPENAI_API_KEY=your_openai_api_key_here
```

#### Option B: Ollama (Local, Free)
1. **Install Ollama**: Download from [https://ollama.ai](https://ollama.ai)

2. **Start Ollama server**:
   ```bash
   ollama serve
   ```

3. **Install an embedding model**:
   ```bash
   # Quick setup with helper script
   python ollama_helper.py setup
   python ollama_helper.py install
   
   # Or manually
   ollama pull nomic-embed-text
   ```

4. **Configure .env**:
   ```bash
   EMBEDDING_PROVIDER=ollama
   OLLAMA_BASE_URL=http://localhost:11434
   OLLAMA_EMBEDDING_MODEL=nomic-embed-text
   ```

### 3. Test Your Setup

```bash
# Test configuration and connections
python test_setup.py

# Test Ollama specifically (if using Ollama)
python ollama_helper.py status
```

### 4. Add Documents

Place your documents in the `documents/` folder:
```bash
# Add your files
documents/
├── article1.txt
├── documentation.md
└── research_paper.pdf
```

### 5. Build Knowledge Base

```bash
# Build the vector database (runs steps 1-4)
python main.py --build

# Force specific provider
python main.py --build --provider ollama
python main.py --build --provider openai
```

### 6. Query the System

```bash
# Single query
python main.py --query "What is machine learning?"

# Interactive mode
python main.py --interactive

# Query with custom parameters
python main.py --query "Explain neural networks" --top-k 3 --no-rerank
```

### 7. Evaluate Performance

```bash
# Run evaluation
python main.py --evaluate
```

## Configuration

Edit `config.py` to customize behavior:

```python
# Chunking parameters
DEFAULT_CHUNK_SIZE = 500  # tokens
DEFAULT_CHUNK_OVERLAP = 50  # tokens

# Retrieval parameters
DEFAULT_TOP_K = 5  # results to return
SIMILARITY_THRESHOLD = 0.7  # minimum similarity

# OpenAI settings
EMBEDDING_MODEL = "text-embedding-3-small"
```

## Pipeline Components

### 1. Ingestion (`src/ingestion.py`)
- Loads documents from the `documents/` folder
- Supports TXT, MD, and PDF files
- Handles encoding issues and file validation
- **Easy to replace**: Swap with S3, database, or API connections

### 2. Chunking (`src/chunking.py`)
- Sentence-based chunking with configurable overlap
- Token counting using tiktoken
- Preserves document metadata
- **Easy to replace**: Upgrade to semantic chunking or LLM-based splitting

### 3. Embedding (`src/embedding.py`)
- OpenAI text-embedding-3-small model
- Batch processing with rate limiting
- Retry logic with exponential backoff
- **Easy to replace**: Use local models (sentence-transformers) or custom embeddings

### 4. Storage (`src/storage.py`)
- In-memory vector database
- JSON persistence for simplicity
- Cosine similarity search
- **Easy to replace**: Upgrade to Pinecone, Weaviate, or Qdrant

### 5. Retrieval (`src/retrieval.py`)
- Cosine similarity ranking
- Simple keyword-based re-ranking
- Context expansion options
- **Easy to replace**: Add hybrid search or advanced re-ranking models

### 6. Evaluation (`src/evaluation.py`)
- Precision, recall, F1-score metrics
- NDCG for relevance scoring
- Speed benchmarking
- **Easy to replace**: Add LLM-based evaluation or custom metrics

## CLI Usage

### Build Knowledge Base
```bash
# Basic build
python main.py --build

# Custom documents folder
python main.py --build --documents-folder /path/to/docs

# Force rebuild existing database
python main.py --build --force-rebuild
```

### Query Knowledge Base
```bash
# Single query
python main.py --query "Your question here"

# Adjust number of results
python main.py --query "Question" --top-k 10

# Disable re-ranking
python main.py --query "Question" --no-rerank
```

### Interactive Mode
```bash
python main.py --interactive
```

### Evaluation
```bash
python main.py --evaluate
```

## API Usage

You can also use the components programmatically:

```python
from src.ingestion import load_documents_from_folder
from src.chunking import chunk_documents
from src.embedding import EmbeddingService
from src.storage import VectorDatabase
from src.retrieval import RetrievalService

# Build knowledge base
documents = load_documents_from_folder("documents/")
chunks = chunk_documents(documents)
embedding_service = EmbeddingService()
embeddings = embedding_service.create_embeddings_for_chunks(chunks)

vector_db = VectorDatabase()
vector_db.add_embeddings(embeddings, chunks)

# Query
retrieval_service = RetrievalService(vector_db, embedding_service)
results = retrieval_service.retrieve_relevant_chunks("your query", top_k=5)
```

## Environment Variables

Create a `.env` file with your chosen provider:

### For OpenAI:
```bash
EMBEDDING_PROVIDER=openai
OPENAI_API_KEY=your_openai_api_key_here
```

### For Ollama:
```bash
EMBEDDING_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_EMBEDDING_MODEL=nomic-embed-text
```

## Ollama Setup Guide

### Why Use Ollama?
- ✅ **Free**: No API costs
- ✅ **Private**: All processing happens locally
- ✅ **Fast**: No network latency
- ✅ **Offline**: Works without internet

### Installation Steps

1. **Install Ollama**:
   - Windows: Download from [ollama.ai](https://ollama.ai)
   - macOS: `brew install ollama`
   - Linux: `curl -fsSL https://ollama.ai/install.sh | sh`

2. **Start Ollama**:
   ```bash
   ollama serve
   ```

3. **Install embedding model**:
   ```bash
   # Use helper script (recommended)
   python ollama_helper.py recommend  # See available models
   python ollama_helper.py install    # Install default model
   python ollama_helper.py test       # Test embedding generation
   
   # Or install manually
   ollama pull nomic-embed-text       # Fast, good quality (768 dimensions)
   ollama pull mxbai-embed-large      # Better quality (1024 dimensions)
   ollama pull all-minilm             # Smallest, fastest (384 dimensions)
   ```

4. **Configure RAG pipeline**:
   ```bash
   python ollama_helper.py setup     # Auto-configure .env file
   ```

### Ollama Helper Commands

```bash
# Check status and available models
python ollama_helper.py status

# See recommended models
python ollama_helper.py recommend

# Install a specific model
python ollama_helper.py install nomic-embed-text

# Test embedding generation
python ollama_helper.py test

# Set up .env for Ollama
python ollama_helper.py setup
```

### Model Recommendations

| Model | Size | Dimensions | Best For |
|-------|------|------------|----------|
| `nomic-embed-text` | 274MB | 768 | **Recommended**: Good balance of speed/quality |
| `mxbai-embed-large` | 669MB | 1024 | Best quality, slower |
| `all-minilm` | 23MB | 384 | Fastest, basic quality |

### Troubleshooting Ollama

- **"Connection refused"**: Start Ollama with `ollama serve`
- **"Model not found"**: Install model with `ollama pull model-name`
- **Slow performance**: Use smaller model like `all-minilm`
- **Memory issues**: Ollama uses RAM, close other applications if needed

## Upgrading Components

Each component is designed to be easily replaceable:

### Upgrade Embeddings
Replace `EmbeddingService` in `src/embedding.py`:
```python
# Current: OpenAI embeddings
# Upgrade to: sentence-transformers, local models, etc.
```

### Upgrade Vector Database
Replace `VectorDatabase` in `src/storage.py`:
```python
# Current: In-memory with JSON persistence  
# Upgrade to: Pinecone, Weaviate, Qdrant, etc.
```

### Upgrade Chunking
Replace functions in `src/chunking.py`:
```python
# Current: Sentence-based chunking
# Upgrade to: Semantic chunking, LLM-based splitting, etc.
```

## Troubleshooting

### Common Issues

1. **No documents found**
   - Check that files are in `documents/` folder
   - Verify file extensions are supported (.txt, .md, .pdf)

2. **OpenAI API errors**
   - Verify API key in `.env` file
   - Check API quotas and billing

3. **Memory issues with large documents**
   - Reduce `DEFAULT_CHUNK_SIZE` in `config.py`
   - Process fewer documents at once

4. **Poor retrieval quality**
   - Adjust `SIMILARITY_THRESHOLD` in `config.py`
   - Try different `top_k` values
   - Check document quality and chunking strategy

## Performance Tips

1. **For large document sets**:
   - Use batch processing for embeddings
   - Consider upgrading to a proper vector database
   - Implement incremental updates

2. **For better retrieval**:
   - Experiment with chunk sizes and overlap
   - Add domain-specific re-ranking
   - Use hybrid search (dense + sparse)

3. **For faster queries**:
   - Pre-compute query embeddings
   - Use approximate nearest neighbor search
   - Cache frequently used results

## Next Steps

This pipeline provides a solid foundation. Consider these upgrades:

1. **Advanced Chunking**: Semantic chunking, recursive splitting
2. **Better Embeddings**: Fine-tuned models, domain-specific embeddings
3. **Production Database**: Pinecone, Weaviate, or Qdrant
4. **Advanced Retrieval**: Hybrid search, learned sparse retrieval
5. **LLM Integration**: Add generation component for full RAG
6. **Evaluation**: Human feedback loops, LLM-based evaluation
7. **Monitoring**: Query analytics, performance tracking

## Contributing

This is a learning-oriented project. Feel free to:
- Add new chunking strategies
- Implement different embedding approaches  
- Add evaluation metrics
- Improve the CLI interface
- Add new file type support

## License

MIT License - feel free to use and modify as needed.