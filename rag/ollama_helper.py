"""
Ollama helper script for managing embedding models
"""
import sys
import requests
import subprocess
from pathlib import Path
from dotenv import load_dotenv
import os

# Load environment
load_dotenv()

def check_ollama_status():
    """Check if Ollama is running and what models are available"""
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    
    try:
        response = requests.get(f"{base_url}/api/tags", timeout=5)
        response.raise_for_status()
        
        models = response.json().get("models", [])
        
        print("🦙 Ollama Status: Running")
        print(f"📍 Server URL: {base_url}")
        print(f"📦 Installed Models: {len(models)}")
        
        if models:
            print("\nAvailable Models:")
            for model in models:
                name = model.get("name", "Unknown")
                size = model.get("size", 0) / (1024**3)  # Convert to GB
                print(f"  • {name} ({size:.2f} GB)")
        else:
            print("\n⚠️  No models installed")
            
        return True
        
    except requests.RequestException:
        print("❌ Ollama Status: Not running or not accessible")
        print(f"📍 Tried URL: {base_url}")
        print("\n💡 To start Ollama:")
        print("   ollama serve")
        return False

def install_embedding_model(model_name: str = None):
    """Install a recommended embedding model"""
    if model_name is None:
        model_name = "nomic-embed-text"
    
    print(f"📥 Installing model: {model_name}")
    print("This may take a few minutes...")
    
    try:
        result = subprocess.run(
            ["ollama", "pull", model_name],
            capture_output=True,
            text=True,
            check=True
        )
        
        print(f"✅ Successfully installed {model_name}")
        print(result.stdout)
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install {model_name}")
        print(f"Error: {e.stderr}")
        return False
    except FileNotFoundError:
        print("❌ Ollama CLI not found")
        print("Please install Ollama from: https://ollama.ai")
        return False

def recommend_models():
    """Recommend good embedding models for RAG"""
    models = {
        "nomic-embed-text": {
            "size": "274MB",
            "description": "Fast, high-quality text embeddings (recommended)",
            "dimensions": 768
        },
        "mxbai-embed-large": {
            "size": "669MB", 
            "description": "Larger model with better performance",
            "dimensions": 1024
        },
        "all-minilm": {
            "size": "23MB",
            "description": "Smallest, fastest option",
            "dimensions": 384
        }
    }
    
    print("🎯 Recommended Embedding Models for RAG:")
    print()
    
    for model, info in models.items():
        print(f"📦 {model}")
        print(f"   Size: {info['size']}")
        print(f"   Dimensions: {info['dimensions']}")
        print(f"   Description: {info['description']}")
        print(f"   Install: ollama pull {model}")
        print()

def test_embedding(model_name: str = None):
    """Test embedding generation with a model"""
    if model_name is None:
        model_name = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
    
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    
    test_text = "This is a test sentence for embedding."
    
    try:
        response = requests.post(
            f"{base_url}/api/embeddings",
            json={
                "model": model_name,
                "prompt": test_text
            },
            timeout=30
        )
        
        response.raise_for_status()
        data = response.json()
        
        if "embedding" in data:
            embedding = data["embedding"]
            print(f"✅ Embedding test successful!")
            print(f"📊 Model: {model_name}")
            print(f"📏 Dimensions: {len(embedding)}")
            print(f"📝 Sample values: {embedding[:5]}...")
            return True
        else:
            print(f"❌ No embedding in response: {data}")
            return False
            
    except Exception as e:
        print(f"❌ Embedding test failed: {str(e)}")
        return False

def setup_ollama_env():
    """Help user set up Ollama environment"""
    env_file = Path(".env")
    
    print("🔧 Setting up Ollama configuration...")
    
    # Read current .env if exists
    env_content = ""
    if env_file.exists():
        with open(env_file, 'r') as f:
            env_content = f.read()
    
    # Check if EMBEDDING_PROVIDER is already set to ollama
    if "EMBEDDING_PROVIDER=ollama" in env_content:
        print("✅ Already configured for Ollama")
        return
    
    # Update .env file
    lines = env_content.split('\n')
    updated = False
    
    for i, line in enumerate(lines):
        if line.startswith("EMBEDDING_PROVIDER="):
            lines[i] = "EMBEDDING_PROVIDER=ollama"
            updated = True
            break
    
    if not updated:
        lines.append("EMBEDDING_PROVIDER=ollama")
    
    # Write back to file
    with open(env_file, 'w') as f:
        f.write('\n'.join(lines))
    
    print("✅ Updated .env file to use Ollama")
    print("📝 Set EMBEDDING_PROVIDER=ollama")

def main():
    """Main CLI interface"""
    if len(sys.argv) < 2:
        print("🦙 Ollama Helper for RAG Pipeline")
        print("\nUsage:")
        print("  python ollama_helper.py status      - Check Ollama status")
        print("  python ollama_helper.py install     - Install recommended model")
        print("  python ollama_helper.py recommend   - Show recommended models")
        print("  python ollama_helper.py test        - Test embedding generation")
        print("  python ollama_helper.py setup       - Configure .env for Ollama")
        return
    
    command = sys.argv[1].lower()
    
    if command == "status":
        check_ollama_status()
    
    elif command == "install":
        model = sys.argv[2] if len(sys.argv) > 2 else None
        install_embedding_model(model)
    
    elif command == "recommend":
        recommend_models()
    
    elif command == "test":
        model = sys.argv[2] if len(sys.argv) > 2 else None
        test_embedding(model)
    
    elif command == "setup":
        setup_ollama_env()
    
    else:
        print(f"Unknown command: {command}")

if __name__ == "__main__":
    main()