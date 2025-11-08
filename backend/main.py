from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api.routes import router
from dotenv import load_dotenv
import os

# Load environment variables from .env file
load_dotenv()

print("Debug: Loading environment variables...")
print(f"Current directory: {os.getcwd()}")
print(f"FINNHUB_API_KEY present: {bool(os.getenv('FINNHUB_API_KEY'))}")
print(f"FINNHUB_API_KEY length: {len(os.getenv('FINNHUB_API_KEY', ''))}")

app = FastAPI(title="Stock Predictor API")

# Configure CORS - Allows frontend react to interact with backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include router with prefix
app.include_router(router, prefix="/api/v1")

# Root route
@app.get("/")
async def root():
    return {"message": "Stock Predictor API is running!"}

# Health check
@app.get("/health")
async def health_check():
    return {"status": "healthy"}

if __name__ == "__main__":
    print("Starting server...")
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)