from pydantic import BaseModel, Field

class IngestResponse(BaseModel):
    """Response model for file ingestion."""
    status: str = Field(..., description="Status of the operation (e.g., success)")
    chunks_processed: int = Field(..., description="Number of text chunks created and stored")
    collection_name: str = Field(..., description="The collection the data was stored in")

class ChatRequest(BaseModel):
    """Request model for the chat endpoint."""
    query: str = Field(..., min_length=3, description="User's question")
    collection_name: str = Field(..., description="The specific knowledge base to query")

class ErrorResponse(BaseModel):
    """Standardized error response."""
    detail: str