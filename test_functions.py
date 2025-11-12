from server import add_numbers_func, greet_user_func

def test_mcp_functions():
    """Test the MCP tool functions directly."""
    print("Testing MCP Server Functions")
    print("=" * 40)
    
    # Test add_numbers
    print("\n🔢 Testing add_numbers function:")
    test_cases = [(5, 3), (10, -2), (0, 0), (100, 25)]
    for a, b in test_cases:
        result = add_numbers_func(a, b)
        print(f"  add_numbers({a}, {b}) = {result}")
    
    print("\n👋 Testing greet_user function:")
    # Test greet_user
    greet_cases = [
        ("Alice", "Hello"),
        ("Bob", "Hi"),
        ("Charlie", "Good morning"),
        ("World", "Hey there")
    ]
    for name, greeting in greet_cases:
        result = greet_user_func(name, greeting)
        print(f"  greet_user('{name}', '{greeting}') = '{result}'")
    
    print("\n✅ All function tests completed!")

if __name__ == "__main__":
    test_mcp_functions()