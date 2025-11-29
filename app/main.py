import logging
import time
from typing import Callable

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware

# OpenAI/Network Exceptions
from openai import APIConnectionError, AuthenticationError
import requests

from app.config import settings
from app.rag_core.models import IngestResponse, ChatRequest, ErrorResponse
from app.rag_core.rag_pipeline import RAGPipeline

# Setup structured logging
logging.basicConfig(
    level=settings.LOG_LEVEL,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("api")

app = FastAPI(title="Production RAG Assistant", version="1.0.0")

# CORS (Adjust origins for production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Middleware for Observability ---
@app.middleware("http")
async def add_process_time_header(request: Request, call_next: Callable):
    start_time = time.time()
    response = await call_next(request)
    process_time = (time.time() - start_time) * 1000
    logger.info(f"Path: {request.url.path} | Method: {request.method} | Latency: {process_time:.2f}ms")
    return response

# --- Exception Handlers ---
@app.exception_handler(APIConnectionError)
@app.exception_handler(requests.exceptions.Timeout)
async def service_unavailable_handler(request: Request, exc: Exception):
    logger.error(f"External Service Error: {str(exc)}")
    return JSONResponse(
        status_code=503,
        content={"detail": "External AI service is currently unavailable. Please try again later."},
    )

@app.exception_handler(AuthenticationError)
async def auth_error_handler(request: Request, exc: Exception):
    logger.critical(f"OpenAI Authentication Failed: {str(exc)}")
    # We return 503 to the client to hide internal config issues, but log critical
    return JSONResponse(
        status_code=503,
        content={"detail": "Service misconfiguration error. Contact admin."},
    )

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Global Error: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal Server Error"},
    )

# --- Endpoints ---

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

@app.post("/api/v1/ingest", response_model=IngestResponse)
async def ingest_document(
    file: UploadFile = File(...),
    collection_name: str = Form(...)
):
    """
    Ingests a document (PDF, MD, TXT) into the vector database.
    Performs chunking (512/50) and embedding.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")
    
    # Allow only specific extensions
    allowed_exts = [".pdf", ".md", ".txt"]
    if not any(file.filename.endswith(ext) for ext in allowed_exts):
        raise HTTPException(status_code=400, detail=f"File type not supported. Allowed: {allowed_exts}")

    return await RAGPipeline.ingest_document(file, collection_name)

@app.post("/api/v1/chat")
async def chat_endpoint(request: ChatRequest):
    """
    RAG Chat endpoint.
    Retrieves context from ChromaDB and streams LLM response.
    """
    try:
        # We need to manually validate collection_name exists in DB logic
        # This is handled inside RAGPipeline.chat_stream, which raises HTTPException(400) if missing
        
        return StreamingResponse(
            RAGPipeline.chat_stream(request),
            media_type="text/event-stream"
        )
    except HTTPException as he:
        raise he
    except Exception as e:
        logger.error(f"Endpoint Error: {e}")
        raise HTTPException(status_code=500, detail="Internal chat processing error")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)