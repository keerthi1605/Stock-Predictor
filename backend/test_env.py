from dotenv import load_dotenv
import os

print("Testing .env file loading...")
print(f"Current directory: {os.getcwd()}")

# List all files in current directory
print("Files in current directory:")
for file in os.listdir('.'):
    print(f"  - {file}")

load_dotenv()

api_key = os.getenv("FINNHUB_API_KEY")
print(f"FINNHUB_API_KEY loaded: {bool(api_key)}")
print(f"API Key length: {len(api_key) if api_key else 0}")
if api_key:
    print(f"API Key first 4 chars: {api_key[:4]}...")