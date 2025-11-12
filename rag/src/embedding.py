"""
Embedding module for creating vector embeddings using OpenAI or Ollama
"""
import time
from typing import List
import numpy as np
from src import Chunk
import config

# Import based on provider
if config.EMBEDDING_PROVIDER == "ollama":
    try:
        from src.ollama_embedding import OllamaEmbeddingService
    except ImportError as e:
        print(f"Warning: Could not import Ollama service: {e}")
        print("Install requests: pip install requests")
else:
    try:
        from openai import OpenAI
    except ImportError as e:
        print(f"Warning: Could not import OpenAI: {e}")
        print("Install openai: pip install openai")


class EmbeddingService:
    """Unified service for creating embeddings using OpenAI or Ollama"""
    
    def __init__(self, provider: str = None, **kwargs):
        """
        Initialize the embedding service
        
        Args:
            provider: "openai" or "ollama" (if None, uses config.EMBEDDING_PROVIDER)
            **kwargs: Provider-specific arguments
        """
        self.provider = provider or config.EMBEDDING_PROVIDER
        self.model = config.EMBEDDING_MODEL
        self.batch_size = config.BATCH_SIZE
        
        if self.provider == "ollama":
            self._init_ollama(**kwargs)
        elif self.provider == "openai":
            self._init_openai(**kwargs)
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")
    
    def _init_ollama(self, base_url: str = None, model: str = None):
        """Initialize Ollama service"""
        try:
            self.service = OllamaEmbeddingService(base_url=base_url, model=model)
            print(f"✓ Initialized Ollama embedding service with model: {self.service.model}")
        except Exception as e:
            raise ValueError(f"Failed to initialize Ollama service: {str(e)}")
    
    def _init_openai(self, api_key: str = None):
        """Initialize OpenAI service"""
        try:
            api_key = api_key or config.OPENAI_API_KEY
            if not api_key:
                raise ValueError("OpenAI API key is required. Set OPENAI_API_KEY environment variable.")
            
            self.client = OpenAI(api_key=api_key)
            print(f"✓ Initialized OpenAI embedding service with model: {self.model}")
        except Exception as e:
            raise ValueError(f"Failed to initialize OpenAI service: {str(e)}")
    
    def create_embeddings_for_chunks(self, chunks: List[Chunk]) -> List[np.ndarray]:
        """
        Create embeddings for a list of chunks
        
        Args:
            chunks: List of Chunk objects
            
        Returns:
            List of numpy arrays containing embeddings
        """
        if self.provider == "ollama":
            return self.service.create_embeddings_for_chunks(chunks)
        else:
            texts = [chunk.content for chunk in chunks]
            embeddings = self.create_embeddings(texts)
            print(f"Created embeddings for {len(chunks)} chunks using {self.provider}")
            return embeddings
    
    def create_embeddings(self, texts: List[str]) -> List[np.ndarray]:
        """
        Create embeddings for a list of texts
        
        Args:
            texts: List of text strings
            
        Returns:
            List of numpy arrays containing embeddings
        """
        if self.provider == "ollama":
            return self.service.create_embeddings(texts)
        else:
            # OpenAI implementation
            embeddings = []
            
            # Process in batches to handle API limits
            for i in range(0, len(texts), self.batch_size):
                batch = texts[i:i + self.batch_size]
                batch_embeddings = self._create_embedding_batch(batch)
                embeddings.extend(batch_embeddings)
                
                # Small delay to avoid rate limits
                if i + self.batch_size < len(texts):
                    time.sleep(0.1)
            
            return embeddings
    
    def create_single_embedding(self, text: str) -> np.ndarray:
        """
        Create embedding for a single text
        
        Args:
            text: Input text string
            
        Returns:
            Numpy array containing the embedding
        """
        if self.provider == "ollama":
            return self.service.create_single_embedding(text)
        else:
            embeddings = self.create_embeddings([text])
            return embeddings[0] if embeddings else None
    
    def _create_embedding_batch(self, texts: List[str]) -> List[np.ndarray]:
        """
        Create embeddings for a batch of texts with retry logic
        
        Args:
            texts: List of text strings
            
        Returns:
            List of numpy arrays containing embeddings
        """
        for attempt in range(config.MAX_RETRIES):
            try:
                # Clean texts (remove excessive whitespace, ensure non-empty)
                cleaned_texts = [self._clean_text(text) for text in texts]
                
                # Call OpenAI API
                response = self.client.embeddings.create(
                    model=self.model,
                    input=cleaned_texts
                )
                
                # Extract embeddings and convert to numpy arrays
                embeddings = []
                for embedding_obj in response.data:
                    embedding = np.array(embedding_obj.embedding, dtype=np.float32)
                    embeddings.append(embedding)
                
                return embeddings
                
            except Exception as e:
                print(f"Attempt {attempt + 1} failed: {str(e)}")
                if attempt < config.MAX_RETRIES - 1:
                    wait_time = config.RETRY_DELAY * (2 ** attempt)  # Exponential backoff
                    print(f"Retrying in {wait_time} seconds...")
                    time.sleep(wait_time)
                else:
                    raise Exception(f"Failed to create embeddings after {config.MAX_RETRIES} attempts: {str(e)}")
    
    def _clean_text(self, text: str) -> str:
        """
        Clean text before embedding
        
        Args:
            text: Input text
            
        Returns:
            Cleaned text string
        """
        # Remove excessive whitespace
        text = ' '.join(text.split())
        
        # Ensure text is not empty
        if not text.strip():
            text = "empty content"
        
        # Truncate if too long (OpenAI has token limits)
        # This is a simple truncation; you might want more sophisticated handling
        if len(text) > 8000:  # Rough character limit
            text = text[:8000] + "..."
        
        return text


def calculate_cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """
    Calculate cosine similarity between two vectors
    
    Args:
        vec1: First vector
        vec2: Second vector
        
    Returns:
        Cosine similarity score (0-1)
    """
    # Normalize vectors
    vec1_norm = vec1 / np.linalg.norm(vec1)
    vec2_norm = vec2 / np.linalg.norm(vec2)
    
    # Calculate dot product
    similarity = np.dot(vec1_norm, vec2_norm)
    
    # Ensure result is in [0, 1] range (sometimes numerical precision issues)
    return max(0.0, min(1.0, float(similarity)))


def batch_cosine_similarity(query_vector: np.ndarray, vectors: List[np.ndarray]) -> List[float]:
    """
    Calculate cosine similarity between a query vector and multiple vectors
    
    Args:
        query_vector: Query vector
        vectors: List of vectors to compare against
        
    Returns:
        List of similarity scores
    """
    if not vectors:
        return []
    
    # Stack vectors for efficient computation
    vector_matrix = np.vstack(vectors)
    
    # Normalize query vector
    query_norm = query_vector / np.linalg.norm(query_vector)
    
    # Normalize all vectors
    vector_norms = vector_matrix / np.linalg.norm(vector_matrix, axis=1, keepdims=True)
    
    # Calculate similarities
    similarities = np.dot(vector_norms, query_norm)
    
    # Ensure results are in [0, 1] range
    similarities = np.clip(similarities, 0.0, 1.0)
    
    return similarities.tolist()