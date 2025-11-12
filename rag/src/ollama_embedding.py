"""
Ollama embedding service for local embeddings
"""
import time
import requests
from typing import List, Dict, Any
import numpy as np
from src import Chunk
import config


class OllamaEmbeddingService:
    """Service for creating embeddings using Ollama local models"""
    
    def __init__(self, base_url: str = None, model: str = None):
        """
        Initialize the Ollama embedding service
        
        Args:
            base_url: Ollama server URL (default: http://localhost:11434)
            model: Model name (default from config)
        """
        self.base_url = base_url or config.OLLAMA_BASE_URL
        self.model = model or config.OLLAMA_EMBEDDING_MODEL
        self.batch_size = config.BATCH_SIZE
        
        # Ensure base_url doesn't end with slash
        self.base_url = self.base_url.rstrip('/')
        
        # Test connection
        self._test_connection()
    
    def _test_connection(self) -> None:
        """Test connection to Ollama server"""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            response.raise_for_status()
            
            # Check if our model is available
            models = response.json().get("models", [])
            model_names = [model.get("name", "").split(":")[0] for model in models]
            
            if self.model not in model_names:
                print(f"Warning: Model '{self.model}' not found in Ollama.")
                print(f"Available models: {model_names}")
                print(f"To install the model, run: ollama pull {self.model}")
            else:
                print(f"✓ Ollama connection successful. Model '{self.model}' available.")
                
        except requests.RequestException as e:
            raise ConnectionError(
                f"Cannot connect to Ollama server at {self.base_url}. "
                f"Make sure Ollama is running. Error: {str(e)}"
            )
    
    def create_embeddings_for_chunks(self, chunks: List[Chunk]) -> List[np.ndarray]:
        """
        Create embeddings for a list of chunks
        
        Args:
            chunks: List of Chunk objects
            
        Returns:
            List of numpy arrays containing embeddings
        """
        texts = [chunk.content for chunk in chunks]
        embeddings = self.create_embeddings(texts)
        
        print(f"Created embeddings for {len(chunks)} chunks using Ollama")
        return embeddings
    
    def create_embeddings(self, texts: List[str]) -> List[np.ndarray]:
        """
        Create embeddings for a list of texts
        
        Args:
            texts: List of text strings
            
        Returns:
            List of numpy arrays containing embeddings
        """
        embeddings = []
        
        # Process texts individually or in small batches
        # Ollama typically processes one at a time more reliably
        for text in texts:
            embedding = self.create_single_embedding(text)
            if embedding is not None:
                embeddings.append(embedding)
            
            # Small delay to avoid overwhelming the local server
            time.sleep(0.01)
        
        return embeddings
    
    def create_single_embedding(self, text: str) -> np.ndarray:
        """
        Create embedding for a single text
        
        Args:
            text: Input text string
            
        Returns:
            Numpy array containing the embedding
        """
        cleaned_text = self._clean_text(text)
        
        for attempt in range(config.MAX_RETRIES):
            try:
                response = self._call_ollama_embeddings(cleaned_text)
                
                if "embedding" in response:
                    embedding = np.array(response["embedding"], dtype=np.float32)
                    return embedding
                else:
                    raise ValueError("No embedding in response")
                    
            except Exception as e:
                print(f"Attempt {attempt + 1} failed: {str(e)}")
                if attempt < config.MAX_RETRIES - 1:
                    wait_time = config.RETRY_DELAY * (2 ** attempt)
                    print(f"Retrying in {wait_time} seconds...")
                    time.sleep(wait_time)
                else:
                    raise Exception(f"Failed to create embedding after {config.MAX_RETRIES} attempts: {str(e)}")
        
        return None
    
    def _call_ollama_embeddings(self, text: str) -> Dict[str, Any]:
        """
        Call Ollama embeddings API
        
        Args:
            text: Text to embed
            
        Returns:
            API response dictionary
        """
        url = f"{self.base_url}/api/embeddings"
        
        payload = {
            "model": self.model,
            "prompt": text
        }
        
        headers = {
            "Content-Type": "application/json"
        }
        
        response = requests.post(
            url, 
            json=payload, 
            headers=headers, 
            timeout=30  # Longer timeout for local processing
        )
        
        response.raise_for_status()
        return response.json()
    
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
        
        # Ollama can typically handle longer texts than OpenAI
        # But still truncate if extremely long
        if len(text) > 16000:  # Character limit
            text = text[:16000] + "..."
        
        return text
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the current model
        
        Returns:
            Dictionary with model information
        """
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            response.raise_for_status()
            
            models = response.json().get("models", [])
            
            for model in models:
                if model.get("name", "").startswith(self.model):
                    return {
                        "name": model.get("name"),
                        "size": model.get("size"),
                        "modified": model.get("modified_at"),
                        "details": model.get("details", {})
                    }
            
            return {"error": f"Model {self.model} not found"}
            
        except Exception as e:
            return {"error": str(e)}