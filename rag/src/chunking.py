"""
Text chunking module for the RAG pipeline
"""
import re
from typing import List
import nltk
from nltk.tokenize import sent_tokenize
import tiktoken
from src import Document, Chunk
import config


# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')


def chunk_documents(documents: List[Document], 
                   chunk_size: int = None, 
                   overlap: int = None) -> List[Chunk]:
    """
    Chunk multiple documents
    
    Args:
        documents: List of Document objects
        chunk_size: Maximum tokens per chunk
        overlap: Number of overlapping tokens between chunks
        
    Returns:
        List of Chunk objects
    """
    if chunk_size is None:
        chunk_size = config.DEFAULT_CHUNK_SIZE
    if overlap is None:
        overlap = config.DEFAULT_CHUNK_OVERLAP
    
    all_chunks = []
    
    for doc in documents:
        chunks = chunk_document(doc, chunk_size, overlap)
        all_chunks.extend(chunks)
        print(f"Created {len(chunks)} chunks from {doc.filename}")
    
    print(f"Total chunks created: {len(all_chunks)}")
    return all_chunks


def chunk_document(document: Document, 
                  chunk_size: int = None, 
                  overlap: int = None) -> List[Chunk]:
    """
    Chunk a single document into smaller pieces
    
    Args:
        document: Document object to chunk
        chunk_size: Maximum tokens per chunk
        overlap: Number of overlapping tokens between chunks
        
    Returns:
        List of Chunk objects
    """
    if chunk_size is None:
        chunk_size = config.DEFAULT_CHUNK_SIZE
    if overlap is None:
        overlap = config.DEFAULT_CHUNK_OVERLAP
    
    # Tokenizer for counting tokens
    encoding = tiktoken.get_encoding("cl100k_base")  # GPT-4 tokenizer
    
    # Split document into sentences
    sentences = sent_tokenize(document.content)
    
    chunks = []
    current_chunk = []
    current_tokens = 0
    start_char_idx = 0
    
    for sentence in sentences:
        sentence_tokens = len(encoding.encode(sentence))
        
        # If adding this sentence would exceed chunk size, finalize current chunk
        if current_tokens + sentence_tokens > chunk_size and current_chunk:
            chunk_text = " ".join(current_chunk)
            end_char_idx = document.content.find(current_chunk[-1]) + len(current_chunk[-1])
            
            chunk = Chunk(
                content=chunk_text,
                document_id=document.filepath,
                chunk_id=f"{document.filename}_chunk_{len(chunks)}",
                start_index=start_char_idx,
                end_index=end_char_idx,
                metadata={
                    **document.metadata,
                    "chunk_index": len(chunks),
                    "token_count": current_tokens
                }
            )
            chunks.append(chunk)
            
            # Handle overlap
            if overlap > 0 and len(current_chunk) > 1:
                # Keep some sentences for overlap
                overlap_sentences = []
                overlap_tokens = 0
                
                for sent in reversed(current_chunk):
                    sent_tokens = len(encoding.encode(sent))
                    if overlap_tokens + sent_tokens <= overlap:
                        overlap_sentences.insert(0, sent)
                        overlap_tokens += sent_tokens
                    else:
                        break
                
                current_chunk = overlap_sentences
                current_tokens = overlap_tokens
                start_char_idx = document.content.find(overlap_sentences[0]) if overlap_sentences else end_char_idx
            else:
                current_chunk = []
                current_tokens = 0
                start_char_idx = end_char_idx
        
        current_chunk.append(sentence)
        current_tokens += sentence_tokens
    
    # Handle remaining content
    if current_chunk:
        chunk_text = " ".join(current_chunk)
        end_char_idx = len(document.content)
        
        chunk = Chunk(
            content=chunk_text,
            document_id=document.filepath,
            chunk_id=f"{document.filename}_chunk_{len(chunks)}",
            start_index=start_char_idx,
            end_index=end_char_idx,
            metadata={
                **document.metadata,
                "chunk_index": len(chunks),
                "token_count": current_tokens
            }
        )
        chunks.append(chunk)
    
    return chunks


def chunk_by_fixed_size(text: str, 
                       chunk_size: int = None, 
                       overlap: int = None) -> List[str]:
    """
    Simple fixed-size chunking (alternative approach)
    
    Args:
        text: Text to chunk
        chunk_size: Number of characters per chunk
        overlap: Number of overlapping characters
        
    Returns:
        List of text chunks
    """
    if chunk_size is None:
        chunk_size = config.DEFAULT_CHUNK_SIZE * 4  # Approximate chars per token
    if overlap is None:
        overlap = config.DEFAULT_CHUNK_OVERLAP * 4
    
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        
        # Try to break at word boundary
        if end < len(text):
            # Find the last space before the chunk end
            last_space = text.rfind(' ', start, end)
            if last_space > start:
                end = last_space
        
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        
        # Move start position considering overlap
        start = max(start + 1, end - overlap)
    
    return chunks


def get_chunk_stats(chunks: List[Chunk]) -> dict:
    """
    Get statistics about chunks
    
    Args:
        chunks: List of Chunk objects
        
    Returns:
        Dictionary with chunk statistics
    """
    if not chunks:
        return {"total_chunks": 0}
    
    encoding = tiktoken.get_encoding("cl100k_base")
    token_counts = [len(encoding.encode(chunk.content)) for chunk in chunks]
    
    return {
        "total_chunks": len(chunks),
        "average_tokens_per_chunk": sum(token_counts) / len(token_counts),
        "min_tokens": min(token_counts),
        "max_tokens": max(token_counts),
        "total_tokens": sum(token_counts)
    }