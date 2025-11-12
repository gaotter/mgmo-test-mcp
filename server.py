from fastmcp import FastMCP
import os
import sys
import uvicorn
from pathlib import Path

# Add the rag directory to the Python path
rag_path = os.path.join(os.path.dirname(__file__), 'rag')
sys.path.insert(0, rag_path)

# Import the RAG functions - we'll handle this dynamically to avoid import errors

# Create MCP server instance
mcp = FastMCP("My Server with RAG")

# Define the original functions first
def add_numbers_func(a: int, b: int) -> int:
    """Add two numbers together."""
    return a + b

def greet_user_func(name: str, greeting: str = "Hello") -> str:
    """Greet a user with a custom message."""
    return f"{greeting}, {name}!"

# RAG Functions
def rag_query_func(question: str, top_k: int = 5) -> str:
    """Query the RAG knowledge base."""
    try:
        # First try the simple keyword-based search as fallback
        from simple_rag_test import simple_rag_query
        return simple_rag_query(question, top_k)
        
    except Exception as e:
        # If that fails, try the subprocess approach
        try:
            import subprocess
            
            # Call the RAG main.py script
            rag_dir = os.path.join(os.path.dirname(__file__), 'rag')
            main_script = os.path.join(rag_dir, 'main.py')
            
            # Run the query command
            result = subprocess.run([
                sys.executable, main_script, 
                '--query', question,
                '--top-k', str(top_k)
            ], capture_output=True, text=True, cwd=rag_dir)
            
            if result.returncode == 0:
                return result.stdout.strip()
            else:
                return f"Error running query: {result.stderr.strip()}"
                
        except Exception as e2:
            return f"Error querying knowledge base: {str(e)} | Subprocess error: {str(e2)}"

def rag_build_func(force_rebuild: bool = False) -> str:
    """Build or rebuild the knowledge base."""
    try:
        import subprocess
        
        # Call the RAG main.py script
        rag_dir = os.path.join(os.path.dirname(__file__), 'rag')
        main_script = os.path.join(rag_dir, 'main.py')
        
        # Prepare command arguments
        cmd = [sys.executable, main_script, '--build']
        if force_rebuild:
            cmd.append('--force-rebuild')
        
        # Run the build command
        result = subprocess.run(cmd, capture_output=True, text=True, cwd=rag_dir)
        
        if result.returncode == 0:
            return f"Knowledge base built successfully!\n{result.stdout.strip()}"
        else:
            return f"Error building knowledge base: {result.stderr.strip()}"
            
    except Exception as e:
        return f"Error building knowledge base: {str(e)}"

# Register them as MCP tools
@mcp.tool()
def add_numbers(a: int, b: int) -> int:
    """Add two numbers together."""
    return add_numbers_func(a, b)

@mcp.tool()
def greet_user(name: str, greeting: str = "Hello") -> str:
    """Greet a user with a custom message."""
    return greet_user_func(name, greeting)

# Register RAG MCP tools
@mcp.tool()
def rag_query(question: str, top_k: int = 5) -> str:
    """
    Query the RAG knowledge base for information.
    
    Args:
        question: The question to ask the knowledge base
        top_k: Number of relevant chunks to retrieve (default: 5)
    
    Returns:
        String with formatted results from the knowledge base
    """
    return rag_query_func(question, top_k)

@mcp.tool()
def rag_build(force_rebuild: bool = False) -> str:
    """
    Build or rebuild the RAG knowledge base from documents.
    
    Args:
        force_rebuild: Whether to rebuild even if database exists (default: False)
    
    Returns:
        String with build status and statistics
    """
    return rag_build_func(force_rebuild)

if __name__ == "__main__":
    print("Starting MCP Server with RAG capabilities...")
    print("=" * 50)
    print("Available tools:")
    print("- add_numbers: Add two numbers together")
    print("- greet_user: Greet a user with a custom message")
    print("- rag_query: Query the RAG knowledge base")
    print("- rag_build: Build or rebuild the knowledge base")
    print()
    print("Make sure you have:")
    print("1. Documents in the rag/documents/ folder")
    print("2. Built the knowledge base using rag_build")
    print("3. Set up your OpenAI API key in environment")
    print()
    print("Starting HTTP server on http://localhost:8000")
    print("Use Ctrl+C to stop the server")
    print()
    
    # Run as HTTP server on localhost
    mcp.run(transport="http", host="localhost", port=8000)
    #app = mcp.http_app()
    #uvicorn.run(app, host="localhost", port=8000)