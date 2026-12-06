from contextlib import asynccontextmanager
import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
import uvicorn

from predict import load_models, predict_url


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_models()
    yield


# Initialize FastAPI app
app = FastAPI(
    title="ML API",
    description="API for ML model serving",
    version="1.0.0",
    lifespan=lifespan,
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Define request model
class URLRequest(BaseModel):
    url: str

@app.get("/")
async def root():
    """Root endpoint - health check"""
    return {"status": "healthy", "message": "Server is running"}

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "message": "Service is operational"}

@app.get("/scan", include_in_schema=False)
async def scanner():
    frontend = Path(__file__).resolve().parents[1] / "frontend" / "index.html"
    return FileResponse(frontend)

@app.post("/predict")
async def predict(request: URLRequest):
    """
    Predict whether a URL is legitimate or phishing
    
    This endpoint analyzes the provided URL using three different machine learning models
    and returns the best prediction based on confidence scores.
    """
    try:
        return predict_url(request.url)
    except Exception as e:
        return {"error": str(e), "status": "failed"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
