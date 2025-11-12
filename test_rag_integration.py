#!/usr/bin/env python3
"""
Test script for the MCP server with RAG integration
"""
import sys
import os

# Add current directory to path
sys.path.append(os.path.dirname(__file__))

# Import and test the functions
from server import rag_query_func, rag_build_func, add_numbers_func, greet_user_func

def test_basic_functions():
    """Test the basic MCP functions"""
    print("🧪 Testing Basic Functions")
    print("-" * 30)
    
    # Test add_numbers
    result = add_numbers_func(10, 5)
    print(f"add_numbers(10, 5) = {result}")
    
    # Test greet_user
    result = greet_user_func("Developer")
    print(f"greet_user('Developer') = {result}")
    print()

def test_rag_functions():
    """Test the RAG functions"""
    print("🤖 Testing RAG Functions")
    print("-" * 30)
    
    # Test rag_build (this will build the knowledge base)
    print("Building knowledge base...")
    result = rag_build_func(force_rebuild=False)
    print(f"Build result: {result}")
    print()
    
    # Test rag_query
    print("Testing query...")
    result = rag_query_func("What is machine learning?", top_k=3)
    print(f"Query result: {result}")
    print()

if __name__ == "__main__":
    print("🚀 Testing MCP Server with RAG Integration")
    print("=" * 50)
    
    test_basic_functions()
    test_rag_functions()
    
    print("✅ Tests completed!")
    print()
    print("You can now use your MCP server with these tools:")
    print("- add_numbers: Add two numbers")
    print("- greet_user: Greet a user")
    print("- rag_query: Query the knowledge base")
    print("- rag_build: Build the knowledge base")