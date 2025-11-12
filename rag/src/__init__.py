"""
Core data models for the RAG pipeline
"""
from dataclasses import dataclass
from typing import Dict, Any, Optional
import numpy as np


@dataclass
class Document:
    """Represents a document loaded from the file system"""
    content: str
    filename: str
    filepath: str
    metadata: Dict[str, Any]
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}
        # Add basic metadata
        self.metadata.update({
            "filename": self.filename,
            "filepath": self.filepath,
            "content_length": len(self.content)
        })


@dataclass
class Chunk:
    """Represents a chunk of text from a document"""
    content: str
    document_id: str
    chunk_id: str
    start_index: int
    end_index: int
    metadata: Dict[str, Any]
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


@dataclass
class SearchResult:
    """Represents a search result from the vector database"""
    chunk: Chunk
    similarity_score: float
    embedding: Optional[np.ndarray] = None


@dataclass
class RetrievalResult:
    """Represents a retrieval result with optional re-ranking"""
    chunk: Chunk
    similarity_score: float
    rerank_score: Optional[float] = None
    
    @property
    def final_score(self) -> float:
        """Returns the final score (rerank score if available, otherwise similarity score)"""
        return self.rerank_score if self.rerank_score is not None else self.similarity_score