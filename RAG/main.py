"""FastAPI entry point for the finance RAG pipeline.

Run:  uvicorn main:app
Docs: http://127.0.0.1:8000/docs
Set RAG_DEBUG=1 to log the retrieved chunks and the raw LLM output.
"""

import logging
import os
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from explore_dataset import load_documents
from ingestion import process_documents, generate_embeddings, create_vector_index
from reranking import reranker
from retrieval import create_bm25_index, retrieve_context, rewrite_query, build_label_index
from validation import answer_rag_query


# ==================================================
# LOGGING
# ==================================================
# Only our own loggers ("rag.*") are verbose; libraries stay at WARNING.

# logging.basicConfig(
#     level=logging.WARNING,
#     format="%(asctime)s %(levelname)s %(name)s: %(message)s",
# )
# logging.getLogger("rag").setLevel(
#     logging.DEBUG if os.getenv("RAG_DEBUG") else logging.INFO
# )
# logger = logging.getLogger("rag.api")


# ==================================================
# STARTUP: BUILD THE INDEXES ONCE
# ==================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once at startup (embedding every chunk is the slow part)."""

    # logger.info("Application starting up...")

    documents = load_documents()
    chunks = generate_embeddings(process_documents(documents))

    app.state.chunks = chunks
    app.state.vector_index = create_vector_index(chunks)
    app.state.bm25_index = create_bm25_index(chunks)
    app.state.label_index = build_label_index(chunks)
    app.state.reranker = reranker   # reuse the model loaded in reranking.py

    #logger.info("Loaded %d pages, created %d chunks", len(documents), len(chunks))

    yield

   # logger.info("Application shutting down...")


app = FastAPI(title="Finance RAG API", lifespan=lifespan)


# ==================================================
# REQUEST / RESPONSE MODELS
# ==================================================

class QuestionRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class Source(BaseModel):
    document_id: str
    page: int


class Evidence(BaseModel):
    metric: str
    value: str
    year: int
    document_id: str
    page: int


class Calculation(BaseModel):
    operation: Optional[str] = None
    result: Optional[str] = None


class AskResponse(BaseModel):
    question: str
    interpreted_question: str
    answer: str
    metric: Optional[str] = None
    value: Optional[str] = None
    year: Optional[int] = None
    unit: Optional[str] = None
    sources: list[Source] = []
    supporting_evidence: list[Evidence] = []
    calculation: Calculation = Calculation()
    insufficient_evidence: bool = False
    error: Optional[str] = None
    arithmetic_corrected: Optional[bool] = None   # only set for calculations


# ==================================================
# ROUTES
# ==================================================

@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/ask", response_model=AskResponse, response_model_exclude_unset=True)
def ask_question(body: QuestionRequest, request: Request):
    """Answer a question about the report.

    200: a verified answer, or an abstention (insufficient_evidence=true).
    502: the LLM layer failed (Ollama down, unparseable output, ...).
    """

    state = request.app.state
    original_question = body.question

    # Map everyday wording ("profit", "excluding taxes") to statement line items
    query = rewrite_query(original_question)
    # logger.debug("question: %r -> %r", original_question, query)

    context = retrieve_context(
        query,
        state.chunks,
        state.vector_index,
        state.bm25_index,
        state.reranker,
        state.label_index
    )

    response = answer_rag_query(query, context)

    if response.get("error"):
        raise HTTPException(status_code=502, detail=response["error"])

    response["question"] = original_question
    response["interpreted_question"] = query

    return response