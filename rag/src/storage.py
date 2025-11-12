"""
Vector database storage module for the RAG pipeline
"""
import json
import pickle
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from src import Chunk, SearchResult
from src.embedding import batch_cosine_similarity
import config


class VectorDatabase:
    """
    In-memory vector database with JSON persistence
    """
    
    def __init__(self, load_from_file: str = None):
        """
        Initialize the vector database
        
        Args:
            load_from_file: Path to load existing database from
        """
        self.chunks: List[Chunk] = []
        self.embeddings: List[np.ndarray] = []
        self.metadata: Dict[str, Any] = {
            "version": "1.0",
            "created_at": None,
            "last_updated": None,
            "total_chunks": 0
        }
        
        if load_from_file:
            self.load_from_file(load_from_file)
    
    def add_embeddings(self, embeddings: List[np.ndarray], chunks: List[Chunk]) -> None:
        """
        Add embeddings and their corresponding chunks to the database
        
        Args:
            embeddings: List of embedding vectors
            chunks: List of corresponding Chunk objects
        """
        if len(embeddings) != len(chunks):
            raise ValueError("Number of embeddings must match number of chunks")
        
        self.embeddings.extend(embeddings)
        self.chunks.extend(chunks)
        
        # Update metadata
        self.metadata["total_chunks"] = len(self.chunks)
        self.metadata["last_updated"] = self._get_current_timestamp()
        
        if self.metadata["created_at"] is None:
            self.metadata["created_at"] = self.metadata["last_updated"]
        
        print(f"Added {len(embeddings)} embeddings to database. Total: {len(self.chunks)}")
    
    def search(self, query_embedding: np.ndarray, top_k: int = None) -> List[SearchResult]:
        """
        Search for similar embeddings
        
        Args:
            query_embedding: Query vector
            top_k: Number of results to return
            
        Returns:
            List of SearchResult objects sorted by similarity
        """
        if top_k is None:
            top_k = config.DEFAULT_TOP_K
        
        if not self.embeddings:
            return []
        
        # Calculate similarities
        similarities = batch_cosine_similarity(query_embedding, self.embeddings)
        
        # Create results with similarity scores
        results = []
        for i, (similarity, chunk) in enumerate(zip(similarities, self.chunks)):
            if similarity >= config.SIMILARITY_THRESHOLD:
                result = SearchResult(
                    chunk=chunk,
                    similarity_score=similarity,
                    embedding=self.embeddings[i]
                )
                results.append(result)
        
        # Sort by similarity (descending) and return top_k
        results.sort(key=lambda x: x.similarity_score, reverse=True)
        return results[:top_k]
    
    def save_to_file(self, filepath: str = None) -> None:
        """
        Save the database to file
        
        Args:
            filepath: Path to save the database to
        """
        if filepath is None:
            filepath = config.VECTOR_DB_FILE
        
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        # Prepare data for serialization
        data = {
            "metadata": self.metadata,
            "chunks": [self._chunk_to_dict(chunk) for chunk in self.chunks],
            "embeddings": [embedding.tolist() for embedding in self.embeddings]
        }
        
        # Save as JSON (embeddings as lists)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        print(f"Database saved to {filepath}")
    
    def load_from_file(self, filepath: str) -> None:
        """
        Load the database from file
        
        Args:
            filepath: Path to load the database from
        """
        filepath = Path(filepath)
        
        if not filepath.exists():
            print(f"Database file not found: {filepath}")
            return
        
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Load metadata
            self.metadata = data.get("metadata", {})
            
            # Load chunks
            chunk_dicts = data.get("chunks", [])
            self.chunks = [self._dict_to_chunk(chunk_dict) for chunk_dict in chunk_dicts]
            
            # Load embeddings
            embedding_lists = data.get("embeddings", [])
            self.embeddings = [np.array(embedding, dtype=np.float32) for embedding in embedding_lists]
            
            print(f"Database loaded from {filepath}. Contains {len(self.chunks)} chunks.")
            
        except Exception as e:
            print(f"Error loading database: {str(e)}")
            raise
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get database statistics
        
        Returns:
            Dictionary with database statistics
        """
        if not self.embeddings:
            return {"total_chunks": 0, "embedding_dimensions": 0}
        
        # Calculate embedding statistics
        embedding_dims = self.embeddings[0].shape[0] if self.embeddings else 0
        
        # Document statistics
        doc_counts = {}
        for chunk in self.chunks:
            doc_id = chunk.document_id
            doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
        
        return {
            "total_chunks": len(self.chunks),
            "embedding_dimensions": embedding_dims,
            "unique_documents": len(doc_counts),
            "chunks_per_document": doc_counts,
            "database_size_mb": self._estimate_size_mb(),
            **self.metadata
        }
    
    def clear(self) -> None:
        """Clear all data from the database"""
        self.chunks = []
        self.embeddings = []
        self.metadata = {
            "version": "1.0",
            "created_at": None,
            "last_updated": None,
            "total_chunks": 0
        }
        print("Database cleared")
    
    def remove_document(self, document_id: str) -> int:
        """
        Remove all chunks from a specific document
        
        Args:
            document_id: Document identifier
            
        Returns:
            Number of chunks removed
        """
        original_count = len(self.chunks)
        
        # Find indices to remove
        indices_to_remove = []
        for i, chunk in enumerate(self.chunks):
            if chunk.document_id == document_id:
                indices_to_remove.append(i)
        
        # Remove in reverse order to maintain indices
        for i in reversed(indices_to_remove):
            del self.chunks[i]
            del self.embeddings[i]
        
        # Update metadata
        self.metadata["total_chunks"] = len(self.chunks)
        self.metadata["last_updated"] = self._get_current_timestamp()
        
        removed_count = original_count - len(self.chunks)
        print(f"Removed {removed_count} chunks from document: {document_id}")
        
        return removed_count
    
    def _chunk_to_dict(self, chunk: Chunk) -> Dict[str, Any]:
        """Convert Chunk object to dictionary for serialization"""
        return {
            "content": chunk.content,
            "document_id": chunk.document_id,
            "chunk_id": chunk.chunk_id,
            "start_index": chunk.start_index,
            "end_index": chunk.end_index,
            "metadata": chunk.metadata
        }
    
    def _dict_to_chunk(self, chunk_dict: Dict[str, Any]) -> Chunk:
        """Convert dictionary to Chunk object"""
        return Chunk(
            content=chunk_dict["content"],
            document_id=chunk_dict["document_id"],
            chunk_id=chunk_dict["chunk_id"],
            start_index=chunk_dict["start_index"],
            end_index=chunk_dict["end_index"],
            metadata=chunk_dict["metadata"]
        )
    
    def _estimate_size_mb(self) -> float:
        """Estimate database size in MB"""
        # Rough estimation
        chunk_size = sum(len(chunk.content.encode('utf-8')) for chunk in self.chunks)
        embedding_size = sum(embedding.nbytes for embedding in self.embeddings)
        total_bytes = chunk_size + embedding_size
        return total_bytes / (1024 * 1024)
    
    def _get_current_timestamp(self) -> str:
        """Get current timestamp as string"""
        from datetime import datetime
        return datetime.now().isoformat()