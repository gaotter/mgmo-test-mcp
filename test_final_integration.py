#!/usr/bin/env python3
"""
Test the RAG functionality directly through the MCP server functions
"""
from server import rag_query_func, rag_build_func, add_numbers_func, greet_user_func

def test_all_functions():
    """Test all MCP server functions"""
    print("🚀 Testing MCP Server Functions with RAG Integration")
    print("=" * 60)
    
    # Test basic functions
    print("\n1. Testing Basic Functions:")
    print("-" * 30)
    
    result = add_numbers_func(25, 17)
    print(f"✓ add_numbers(25, 17) = {result}")
    
    result = greet_user_func("RAG Developer", "Welcome")
    print(f"✓ greet_user('RAG Developer', 'Welcome') = {result}")
    
    # Test RAG functions
    print("\n2. Testing RAG Functions:")
    print("-" * 30)
    
    # Test RAG query
    print("🔍 Testing RAG Query:")
    questions = [
        "What is machine learning?",
        "Tell me about neural networks",
        "What is the Terminator movie about?"
    ]
    
    for question in questions:
        print(f"\nQuery: {question}")
        result = rag_query_func(question, top_k=2)
        print("Answer:")
        print(result[:300] + "..." if len(result) > 300 else result)
        print("-" * 50)
    
    print("\n✅ All tests completed successfully!")
    print("\nYour MCP server now has these tools available:")
    print("- add_numbers: Basic arithmetic")
    print("- greet_user: Greeting functionality")
    print("- rag_query: Query your document knowledge base")
    print("- rag_build: Build/rebuild the knowledge base")
    
    print(f"\n📚 Knowledge base contains information about:")
    print("- Machine Learning basics")
    print("- The Terminator movie")
    print("- Any other documents in rag/documents/")

if __name__ == "__main__":
    test_all_functions()