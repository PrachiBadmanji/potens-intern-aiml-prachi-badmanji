"""Pydantic request/response models shared across the API and Streamlit UI."""
from typing import List, Optional

from pydantic import BaseModel, Field


class Citation(BaseModel):
    source: str = Field(..., description="Original PDF filename")
    page: int = Field(..., description="1-indexed page number in the source PDF")
    chunk_id: str = Field(..., description="Unique identifier of the retrieved chunk")
    snippet: str = Field(..., description="Supporting text snippet from the chunk")
    score: float = Field(..., description="Similarity score (higher = more relevant)")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User question, any supported language")
    top_k: Optional[int] = Field(None, ge=1, le=20, description="Number of chunks to retrieve")
    source_filter: Optional[str] = Field(
        None, description="Optional: restrict retrieval to a single source filename"
    )


class AskResponse(BaseModel):
    question: str
    answer: str
    answer_language: str
    is_supported: bool
    citations: List[Citation]


class ContradictRequest(BaseModel):
    doc1: str = Field(..., description="Filename of the first document")
    doc2: str = Field(..., description="Filename of the second document")
    topic: str = Field(..., min_length=1, description="Topic to compare across the two documents")
    top_k: Optional[int] = Field(None, ge=1, le=20)


class ContradictResponse(BaseModel):
    doc1: str
    doc2: str
    topic: str
    verdict: str  # "contradiction" | "agreement" | "insufficient_information" | "unrelated"
    explanation: str
    doc1_citations: List[Citation]
    doc2_citations: List[Citation]


class IngestResponse(BaseModel):
    files_processed: List[str]
    total_chunks: int
    skipped_files: List[str]


class HealthResponse(BaseModel):
    status: str
    collection_count: int
