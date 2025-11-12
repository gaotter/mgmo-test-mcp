"""
Configuration settings for the RAG pipeline
"""
import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent
DOCUMENTS_FOLDER = PROJECT_ROOT / "documents"
DATA_FOLDER = PROJECT_ROOT / "data"
VECTOR_DB_FILE = DATA_FOLDER / "vector_database.json"

# Embedding Configuration
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "openai")  # "openai" or "ollama"

# OpenAI Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"  # Cost-effective option
OPENAI_EMBEDDING_DIMENSIONS = 1536  # Dimensions for text-embedding-3-small

# Ollama Configuration  
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
OLLAMA_EMBEDDING_DIMENSIONS = 768  # Default for nomic-embed-text

# Dynamic configuration based on provider
if EMBEDDING_PROVIDER == "ollama":
    EMBEDDING_MODEL = OLLAMA_EMBEDDING_MODEL
    EMBEDDING_DIMENSIONS = OLLAMA_EMBEDDING_DIMENSIONS
else:
    EMBEDDING_MODEL = OPENAI_EMBEDDING_MODEL
    EMBEDDING_DIMENSIONS = OPENAI_EMBEDDING_DIMENSIONS

# Chunking Configuration
DEFAULT_CHUNK_SIZE = 500  # tokens
DEFAULT_CHUNK_OVERLAP = 50  # tokens
MAX_CHUNK_SIZE = 1000  # Maximum allowed chunk size

# Retrieval Configuration
DEFAULT_TOP_K = 5  # Number of chunks to retrieve
SIMILARITY_THRESHOLD = 0.3  # Minimum similarity score (lowered for better recall)

# API Configuration
MAX_RETRIES = 3
RETRY_DELAY = 1.0  # seconds
BATCH_SIZE = 100  # For batch processing embeddings

# Supported file types
SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}

# Evaluation Configuration
EVAL_METRICS = ["precision", "recall", "f1_score"]