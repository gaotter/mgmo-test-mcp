"""
Simple RAG query function that works with existing vector database
without requiring new API calls for testing
"""
import json
import os
from typing import List, Dict, Any

def simple_rag_query(question: str, top_k: int = 3) -> str:
    """
    Simple RAG query that searches existing chunks using keyword matching
    """
    try:
        # Path to vector database
        vector_db_path = os.path.join(os.path.dirname(__file__), 'rag', 'data', 'vector_database.json')
        
        if not os.path.exists(vector_db_path):
            return "Vector database not found. Please build the knowledge base first."
        
        # Load the database
        with open(vector_db_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        chunks = data.get('chunks', [])
        if not chunks:
            return "No chunks found in the database."
        
        # Simple keyword-based search (fallback when no API available)
        question_words = set(question.lower().split())
        scored_chunks = []
        
        for chunk in chunks:
            content = chunk['content'].lower()
            # Count matching words
            matches = sum(1 for word in question_words if word in content)
            if matches > 0:
                score = matches / len(question_words)  # Rough relevance score
                scored_chunks.append((score, chunk))
        
        # Sort by score and take top k
        scored_chunks.sort(key=lambda x: x[0], reverse=True)
        top_chunks = scored_chunks[:top_k]
        
        if not top_chunks:
            return f"No relevant information found for: {question}"
        
        # Format results
        result_parts = [f"Results for: {question}\n" + "="*50]
        
        for i, (score, chunk) in enumerate(top_chunks, 1):
            content = chunk['content']
            # Truncate if too long
            if len(content) > 500:
                content = content[:500] + "..."
            
            result_parts.append(f"\nResult {i} (relevance: {score:.2f}):")
            result_parts.append("-" * 30)
            result_parts.append(content)
        
        return "\n".join(result_parts)
        
    except Exception as e:
        return f"Error searching database: {str(e)}"

if __name__ == "__main__":
    # Test the function
    test_query = "What is machine learning?"
    result = simple_rag_query(test_query)
    print(result)