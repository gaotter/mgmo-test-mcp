"""
Document ingestion module for the RAG pipeline
"""
import os
from pathlib import Path
from typing import List
import PyPDF2
from src import Document
import config


def load_documents_from_folder(folder_path: str = None) -> List[Document]:
    """
    Load all supported documents from a folder
    
    Args:
        folder_path: Path to the folder containing documents
        
    Returns:
        List of Document objects
    """
    if folder_path is None:
        folder_path = config.DOCUMENTS_FOLDER
    
    folder_path = Path(folder_path)
    documents = []
    
    if not folder_path.exists():
        print(f"Warning: Documents folder {folder_path} does not exist")
        return documents
    
    for file_path in folder_path.rglob("*"):
        if file_path.is_file() and file_path.suffix.lower() in config.SUPPORTED_EXTENSIONS:
            try:
                document = load_single_document(file_path)
                if document:
                    documents.append(document)
                    print(f"Loaded: {file_path.name}")
            except Exception as e:
                print(f"Error loading {file_path}: {str(e)}")
    
    print(f"Loaded {len(documents)} documents from {folder_path}")
    return documents


def load_single_document(file_path: Path) -> Document:
    """
    Load a single document from file
    
    Args:
        file_path: Path to the document file
        
    Returns:
        Document object or None if failed
    """
    file_path = Path(file_path)
    
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    
    if file_path.suffix.lower() not in config.SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {file_path.suffix}")
    
    content = ""
    metadata = {
        "file_size": file_path.stat().st_size,
        "file_extension": file_path.suffix.lower()
    }
    
    try:
        if file_path.suffix.lower() == ".pdf":
            content = _extract_pdf_text(file_path)
        else:
            # Handle text files (txt, md, etc.)
            content = _extract_text_file(file_path)
        
        # Basic content validation
        if not content.strip():
            print(f"Warning: Empty content in {file_path}")
            return None
        
        return Document(
            content=content,
            filename=file_path.name,
            filepath=str(file_path),
            metadata=metadata
        )
        
    except Exception as e:
        print(f"Error processing {file_path}: {str(e)}")
        return None


def _extract_text_file(file_path: Path) -> str:
    """Extract text from text-based files"""
    encodings = ['utf-8', 'latin-1', 'cp1252']
    
    for encoding in encodings:
        try:
            with open(file_path, 'r', encoding=encoding) as file:
                return file.read()
        except UnicodeDecodeError:
            continue
    
    raise ValueError(f"Could not decode file {file_path} with any supported encoding")


def _extract_pdf_text(file_path: Path) -> str:
    """Extract text from PDF files"""
    text_content = ""
    
    with open(file_path, 'rb') as file:
        pdf_reader = PyPDF2.PdfReader(file)
        
        for page_num, page in enumerate(pdf_reader.pages):
            try:
                page_text = page.extract_text()
                if page_text.strip():
                    text_content += f"\n--- Page {page_num + 1} ---\n"
                    text_content += page_text
            except Exception as e:
                print(f"Error extracting page {page_num + 1} from {file_path}: {str(e)}")
    
    return text_content.strip()


def get_document_stats(documents: List[Document]) -> dict:
    """
    Get statistics about loaded documents
    
    Args:
        documents: List of Document objects
        
    Returns:
        Dictionary with document statistics
    """
    if not documents:
        return {"total_documents": 0}
    
    total_chars = sum(len(doc.content) for doc in documents)
    extensions = {}
    
    for doc in documents:
        ext = doc.metadata.get("file_extension", "unknown")
        extensions[ext] = extensions.get(ext, 0) + 1
    
    return {
        "total_documents": len(documents),
        "total_characters": total_chars,
        "average_document_length": total_chars / len(documents),
        "file_types": extensions
    }