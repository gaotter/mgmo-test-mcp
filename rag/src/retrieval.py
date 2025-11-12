"""
Retrieval module for querying the RAG system
"""
from typing import List, Optional
import numpy as np
from src import Chunk, SearchResult, RetrievalResult
from src.storage import VectorDatabase
from src.embedding import EmbeddingService
import config


class RetrievalService:
    """
    Service for retrieving relevant information from the vector database
    """
    
    def __init__(self, vector_db: VectorDatabase, embedding_service: EmbeddingService):
        """
        Initialize the retrieval service
        
        Args:
            vector_db: Vector database instance
            embedding_service: Embedding service for query processing
        """
        self.vector_db = vector_db
        self.embedding_service = embedding_service
    
    def retrieve_relevant_chunks(self, 
                                query: str, 
                                top_k: int = None,
                                similarity_threshold: float = None,
                                enable_reranking: bool = True) -> List[RetrievalResult]:
        """
        Retrieve relevant chunks for a query
        
        Args:
            query: User query string
            top_k: Number of chunks to retrieve
            similarity_threshold: Minimum similarity threshold
            enable_reranking: Whether to apply re-ranking
            
        Returns:
            List of RetrievalResult objects
        """
        if top_k is None:
            top_k = config.DEFAULT_TOP_K
        if similarity_threshold is None:
            similarity_threshold = config.SIMILARITY_THRESHOLD
        
        # Create query embedding
        query_embedding = self.embedding_service.create_single_embedding(query)
        if query_embedding is None:
            return []
        
        # Search vector database
        search_results = self.vector_db.search(query_embedding, top_k * 2)  # Get more for re-ranking
        
        # Filter by similarity threshold
        filtered_results = [
            result for result in search_results 
            if result.similarity_score >= similarity_threshold
        ]
        
        # Convert to RetrievalResults
        retrieval_results = [
            RetrievalResult(
                chunk=result.chunk,
                similarity_score=result.similarity_score
            )
            for result in filtered_results
        ]
        
        # Apply re-ranking if enabled
        if enable_reranking:
            retrieval_results = self.rerank_results(retrieval_results, query)
        
        # Return top_k results
        return retrieval_results[:top_k]
    
    def rerank_results(self, results: List[RetrievalResult], query: str) -> List[RetrievalResult]:
        """
        Re-rank retrieval results (placeholder implementation)
        
        This is a placeholder function that can be replaced with more sophisticated
        re-ranking approaches like cross-encoders, keyword matching, etc.
        
        Args:
            results: List of RetrievalResult objects
            query: Original query string
            
        Returns:
            Re-ranked list of RetrievalResult objects
        """
        # Current implementation: simple keyword-based boost
        query_tokens = set(query.lower().split())
        
        for result in results:
            # Calculate keyword overlap score
            content_tokens = set(result.chunk.content.lower().split())
            overlap = len(query_tokens.intersection(content_tokens))
            keyword_score = overlap / len(query_tokens) if query_tokens else 0
            
            # Combine similarity and keyword scores
            # This is a simple combination - can be made more sophisticated
            combined_score = (result.similarity_score * 0.7) + (keyword_score * 0.3)
            result.rerank_score = combined_score
        
        # Sort by re-ranked score
        results.sort(key=lambda x: x.final_score, reverse=True)
        
        return results
    
    def search_with_context(self, 
                           query: str, 
                           context_window: int = 1,
                           top_k: int = None) -> List[RetrievalResult]:
        """
        Retrieve chunks with surrounding context
        
        Args:
            query: User query string
            context_window: Number of adjacent chunks to include as context
            top_k: Number of primary chunks to retrieve
            
        Returns:
            List of RetrievalResult objects with expanded context
        """
        # Get primary results
        primary_results = self.retrieve_relevant_chunks(query, top_k)
        
        # Expand each result with context
        expanded_results = []
        
        for result in primary_results:
            # Find adjacent chunks from the same document
            document_chunks = [
                (i, chunk) for i, chunk in enumerate(self.vector_db.chunks)
                if chunk.document_id == result.chunk.document_id
            ]
            
            # Sort by chunk index if available
            if document_chunks and 'chunk_index' in result.chunk.metadata:
                document_chunks.sort(key=lambda x: x[1].metadata.get('chunk_index', 0))
            
            # Find the position of current chunk
            current_chunk_pos = None
            for pos, (_, chunk) in enumerate(document_chunks):
                if chunk.chunk_id == result.chunk.chunk_id:
                    current_chunk_pos = pos
                    break
            
            if current_chunk_pos is not None:
                # Get context chunks
                start_pos = max(0, current_chunk_pos - context_window)
                end_pos = min(len(document_chunks), current_chunk_pos + context_window + 1)
                
                context_chunks = [document_chunks[i][1] for i in range(start_pos, end_pos)]
                
                # Combine content
                combined_content = "\n\n".join([chunk.content for chunk in context_chunks])
                
                # Create expanded chunk
                expanded_chunk = Chunk(
                    content=combined_content,
                    document_id=result.chunk.document_id,
                    chunk_id=f"{result.chunk.chunk_id}_with_context",
                    start_index=context_chunks[0].start_index,
                    end_index=context_chunks[-1].end_index,
                    metadata={
                        **result.chunk.metadata,
                        "context_window": context_window,
                        "original_chunk_id": result.chunk.chunk_id
                    }
                )
                
                # Create expanded result
                expanded_result = RetrievalResult(
                    chunk=expanded_chunk,
                    similarity_score=result.similarity_score,
                    rerank_score=result.rerank_score
                )
                
                expanded_results.append(expanded_result)
            else:
                # Fallback to original result if context expansion fails
                expanded_results.append(result)
        
        return expanded_results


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
    
    # Ensure result is in [0, 1] range
    return max(0.0, min(1.0, float(similarity)))


def format_retrieval_results(results: List[RetrievalResult], 
                           include_metadata: bool = False,
                           max_content_length: int = 500) -> str:
    """
    Format retrieval results for display
    
    Args:
        results: List of RetrievalResult objects
        include_metadata: Whether to include chunk metadata
        max_content_length: Maximum length of content to display
        
    Returns:
        Formatted string representation
    """
    if not results:
        return "No relevant results found."
    
    formatted_results = []
    
    for i, result in enumerate(results, 1):
        content = result.chunk.content
        if len(content) > max_content_length:
            content = content[:max_content_length] + "..."
        
        result_text = f"\n--- Result {i} ---\n"
        result_text += f"Similarity Score: {result.similarity_score:.3f}\n"
        
        if result.rerank_score is not None:
            result_text += f"Rerank Score: {result.rerank_score:.3f}\n"
        
        result_text += f"Source: {result.chunk.metadata.get('filename', 'Unknown')}\n"
        result_text += f"Content: {content}\n"
        
        if include_metadata:
            result_text += f"Metadata: {result.chunk.metadata}\n"
        
        formatted_results.append(result_text)
    
    return "\n".join(formatted_results)