import asyncio
import json
import subprocess
from typing import Dict, Any, List, Optional

class MCPClient:
    """A simple MCP client that communicates with MCP servers via subprocess."""
    
    def __init__(self, server_command: str, server_args: List[str] = None):
        """
        Initialize MCP client.
        
        Args:
            server_command: Command to run the MCP server (e.g., "python")
            server_args: Arguments for the server command (e.g., ["server.py"])
        """
        self.server_command = server_command
        self.server_args = server_args or []
        self.process: Optional[subprocess.Popen] = None
        self.connected = False
        self.request_id = 1
    
    def _get_next_id(self) -> int:
        """Get next request ID."""
        self.request_id += 1
        return self.request_id
    
    async def connect(self):
        """Connect to the MCP server."""
        try:
            # Start the server process
            self.process = subprocess.Popen(
                [self.server_command] + self.server_args,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=0  # Unbuffered
            )
            
            # Send initialize request
            init_request = {
                "jsonrpc": "2.0",
                "id": self._get_next_id(),
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {
                        "name": "test-client",
                        "version": "1.0.0"
                    }
                }
            }
            
            # Send request
            request_line = json.dumps(init_request) + "\n"
            self.process.stdin.write(request_line)
            self.process.stdin.flush()
            
            # Read response
            response_line = self.process.stdout.readline().strip()
            if not response_line:
                raise Exception("No response from server")
            
            response = json.loads(response_line)
            
            if "result" in response:
                self.connected = True
                print("✅ Connected to MCP server successfully!")
                print(f"Server capabilities: {response['result'].get('capabilities', {})}")
                
                # Send initialized notification
                initialized_notification = {
                    "jsonrpc": "2.0",
                    "method": "notifications/initialized"
                }
                
                notification_line = json.dumps(initialized_notification) + "\n"
                self.process.stdin.write(notification_line)
                self.process.stdin.flush()
                
            else:
                print(f"❌ Server initialization failed: {response}")
                if "error" in response:
                    print(f"Error: {response['error']}")
                    
        except Exception as e:
            print(f"❌ Failed to connect to MCP server: {e}")
            if self.process:
                self.process.terminate()
                self.process = None
    
    async def send_request(self, method: str, params: Dict[str, Any] = None) -> Dict[str, Any]:
        """Send a JSON-RPC request to the server."""
        if not self.connected or not self.process:
            raise Exception("Not connected to server")
        
        request = {
            "jsonrpc": "2.0",
            "id": self._get_next_id(),
            "method": method
        }
        
        if params is not None:
            request["params"] = params
        
        # Send request
        request_line = json.dumps(request) + "\n"
        self.process.stdin.write(request_line)
        self.process.stdin.flush()
        
        # Read response
        response_line = self.process.stdout.readline().strip()
        if not response_line:
            raise Exception("No response from server")
        
        return json.loads(response_line)
    
    async def list_tools(self) -> List[Dict[str, Any]]:
        """List available tools from the MCP server."""
        if not self.connected:
            await self.connect()
        
        try:
            response = await self.send_request("tools/list")
            
            if "result" in response:
                tools = response["result"].get("tools", [])
                return tools
            else:
                print(f"❌ Failed to list tools: {response}")
                return []
                
        except Exception as e:
            print(f"❌ Error listing tools: {e}")
            return []
    
    async def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Any:
        """Call a tool on the MCP server."""
        if not self.connected:
            await self.connect()
        
        try:
            response = await self.send_request("tools/call", {
                "name": tool_name,
                "arguments": arguments
            })
            
            if "result" in response:
                return response["result"]
            else:
                print(f"❌ Tool call failed: {response}")
                if "error" in response:
                    print(f"Error: {response['error']}")
                return None
                
        except Exception as e:
            print(f"❌ Error calling tool {tool_name}: {e}")
            return None
    
    async def disconnect(self):
        """Disconnect from the MCP server."""
        try:
            if self.process:
                self.process.terminate()
                self.process.wait(timeout=5)
                self.process = None
            
            self.connected = False
            print("✅ Disconnected from MCP server")
            
        except subprocess.TimeoutExpired:
            print("⚠️  Server didn't terminate gracefully, killing process")
            if self.process:
                self.process.kill()
                self.process = None
        except Exception as e:
            print(f"❌ Error during disconnect: {e}")

# Test functions
async def test_mcp_client():
    """Test the MCP client with your server."""
    print("🚀 Testing MCP Client")
    print("=" * 50)
    
    # Create client instance
    client = MCPClient("python", ["server.py"])
    
    try:
        # Connect to server
        await client.connect()
        
        if not client.connected:
            print("❌ Failed to establish connection")
            return
        
        # List available tools
        print("\n📋 Listing available tools...")
        tools = await client.list_tools()
        
        if tools:
            print(f"Found {len(tools)} tools:")
            for tool in tools:
                name = tool.get('name', 'Unknown')
                description = tool.get('description', 'No description')
                print(f"  • {name}: {description}")
        else:
            print("No tools found")
        
        # Test add_numbers tool
        print("\n🧮 Testing add_numbers tool...")
        result = await client.call_tool("add_numbers", {"a": 15, "b": 25})
        print(f"add_numbers(15, 25) = {result}")
        
        # Test greet_user tool
        print("\n👋 Testing greet_user tool...")
        result = await client.call_tool("greet_user", {"name": "MCP Client", "greeting": "Hello"})
        print(f"greet_user('MCP Client', 'Hello') = {result}")
        
        # Test with different parameters
        print("\n🎉 Testing greet_user with custom greeting...")
        result = await client.call_tool("greet_user", {"name": "Developer", "greeting": "Welcome"})
        print(f"greet_user('Developer', 'Welcome') = {result}")
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # Always disconnect
        await client.disconnect()

# Simple synchronous wrapper for testing
def test_client_sync():
    """Synchronous wrapper for testing."""
    asyncio.run(test_mcp_client())

# Interactive client
async def interactive_client():
    """Interactive MCP client for manual testing."""
    print("🎮 Interactive MCP Client")
    print("=" * 30)
    print("Commands:")
    print("  list - List available tools")
    print("  add <a> <b> - Call add_numbers tool")
    print("  greet <name> [greeting] - Call greet_user tool")
    print("  quit - Exit")
    print()
    
    client = MCPClient("python", ["server.py"])
    await client.connect()
    
    if not client.connected:
        print("❌ Failed to connect to server")
        return
    
    try:
        while True:
            try:
                command = input("mcp> ").strip().split()
            except EOFError:
                break
            
            if not command:
                continue
            
            if command[0] == "quit":
                break
            elif command[0] == "list":
                tools = await client.list_tools()
                if tools:
                    for tool in tools:
                        print(f"  {tool.get('name')}: {tool.get('description')}")
                else:
                    print("  No tools available")
            elif command[0] == "add" and len(command) >= 3:
                try:
                    a, b = int(command[1]), int(command[2])
                    result = await client.call_tool("add_numbers", {"a": a, "b": b})
                    print(f"  Result: {result}")
                except ValueError:
                    print("  Error: Please provide two integers")
            elif command[0] == "greet" and len(command) >= 2:
                name = command[1]
                greeting = command[2] if len(command) > 2 else "Hello"
                result = await client.call_tool("greet_user", {"name": name, "greeting": greeting})
                print(f"  Result: {result}")
            else:
                print("  Unknown command or invalid arguments")
    
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
    
    finally:
        await client.disconnect()

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "interactive":
        asyncio.run(interactive_client())
    else:
        test_client_sync()