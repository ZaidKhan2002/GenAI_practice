"""FastAPI entry point for the finance RAG pipeline.

Run:  uvicorn main:app
Docs: http://127.0.0.1:8000/docs

Environment variables:
    RAG_API_KEY            required, 32+ characters
    RATE_LIMIT_PER_MINUTE  optional, default 10
    RAG_DEBUG=1            local use only: logs chunks and raw LLM output
"""

import os
import logging
import secrets
import threading
import time
import unicodedata
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, ConfigDict, Field, field_validator

from rag.explore_dataset import load_documents
from rag.ingestion import process_documents, generate_embeddings, create_vector_index
from rag.reranking import reranker
from rag.retrieval import (
    create_bm25_index,
    retrieve_context,
    rewrite_query,
    build_label_index,
)
from rag.validation import answer_rag_query
from rag.observability import LogRequests, setup_logging
from rag.health import check_ollama
from rag.metrics import record_outcome, snapshot


# ==================================================
# LOGGING
# ==================================================
# Only our own loggers ("rag.*") are verbose; libraries stay at WARNING.

setup_logging(debug=os.getenv("RAG_DEBUG") == "1")
logger = logging.getLogger("rag.api")


# ==================================================
# SECURITY: API KEY, RATE LIMIT, BODY SIZE
# ==================================================

API_KEY = os.getenv("RAG_API_KEY", "")
RATE_LIMIT = int(os.getenv("RATE_LIMIT_PER_MINUTE", "10"))
MAX_BODY_BYTES = 8192

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

# In memory only: resets on restart and is not shared between workers
_hits = defaultdict(deque)
_hits_lock = threading.Lock()


def check_rate_limit(request: Request):
    """Allow RATE_LIMIT requests per client IP in any 60-second window."""

    client = request.client.host if request.client else "unknown"
    now = time.monotonic()

    with _hits_lock:
        hits = _hits[client]

        while hits and now - hits[0] >= 60:
            hits.popleft()

        if len(hits) >= RATE_LIMIT:
            raise HTTPException(
                status_code=429,
                detail="Too many requests",
                headers={"Retry-After": "60"},
            )

        hits.append(now)


def require_api_key(key: Optional[str] = Depends(api_key_header)):
    if not key or not secrets.compare_digest(key.encode(), API_KEY.encode()):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


class LimitBodySize:
    """Reject request bodies larger than max_bytes with a 413."""

    def __init__(self, app, max_bytes=MAX_BODY_BYTES):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        body, more = b"", True

        while more:
            message = await receive()

            if message["type"] == "http.disconnect":
                return

            body += message.get("body", b"")
            more = message.get("more_body", False)

            if len(body) > self.max_bytes:
                reply = JSONResponse(
                    {"detail": "Request too large"}, status_code=413
                )
                return await reply(scope, receive, send)

        sent = False

        async def replay():
            """Hand the already-read body to the application once."""
            nonlocal sent

            if not sent:
                sent = True
                return {"type": "http.request", "body": body, "more_body": False}

            return await receive()

        await self.app(scope, replay, send)


# ==================================================
# STARTUP: BUILD THE INDEXES ONCE
# ==================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once at startup (embedding every chunk is the slow part)."""

    if len(API_KEY) < 32:
        raise RuntimeError("Set RAG_API_KEY to a random key of 32+ characters")

    logger.info("Application starting up...")

    documents = load_documents()
    chunks = generate_embeddings(process_documents(documents))

    app.state.chunks = chunks
    app.state.vector_index = create_vector_index(chunks)
    app.state.bm25_index = create_bm25_index(chunks)
    app.state.label_index = build_label_index(chunks)
    app.state.reranker = reranker   # reuse the model loaded in reranking.py

    logger.info("Loaded %d pages, created %d chunks", len(documents), len(chunks))

    yield

    logger.info("Application shutting down...")


app = FastAPI(title="Finance RAG API", lifespan=lifespan)
app.add_middleware(LimitBodySize)
app.add_middleware(LogRequests)


@app.exception_handler(RequestValidationError)
async def handle_validation_error(request: Request, exc: RequestValidationError):
    # Leave out "input", "ctx" and "loc", which can repeat what the user sent
    errors = [{"type": e["type"], "msg": e["msg"]} for e in exc.errors()]

    return JSONResponse(status_code=422, content={"detail": errors})


# ==================================================
# REQUEST / RESPONSE MODELS
# ==================================================

class QuestionRequest(BaseModel):
    # Strips surrounding whitespace before the length check; rejects unknown fields
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(min_length=3, max_length=500)

    @field_validator("question")
    @classmethod
    def reject_control_characters(cls, value: str) -> str:
        # Unicode "C" categories include control and invisible format characters
        if any(unicodedata.category(ch).startswith("C") for ch in value):
            raise ValueError("question contains unsupported characters")

        return value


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
    sources: list[Source] = Field(default_factory=list)
    supporting_evidence: list[Evidence] = Field(default_factory=list)
    calculation: Calculation = Field(default_factory=Calculation)
    insufficient_evidence: bool = False
    error: Optional[str] = None
    arithmetic_corrected: Optional[bool] = None   # only set for calculations


# ==================================================
# ROUTES
# ==================================================

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.get("/ready")
def readiness_check():
    status = check_ollama()

    return JSONResponse(
        status_code=200 if status == "ok" else 503,
        content={"status": "ready" if status == "ok" else "not_ready",
                 "ollama": status},
    )

@app.get("/metrics", dependencies=[Depends(require_api_key)])
def metrics():
    return snapshot()

@app.post(
    "/ask",
    response_model=AskResponse,
    response_model_exclude_unset=True,
    # Order matters: failed key attempts also count toward the rate limit
    dependencies=[Depends(check_rate_limit), Depends(require_api_key)],
)
def ask_question(body: QuestionRequest, request: Request):
    """Answer a question about the report.

    200: a verified answer, or an abstention (insufficient_evidence=true).
    502: the LLM layer failed (Ollama down, unparseable output, ...).
    """

    state = request.app.state
    original_question = body.question

    # Map everyday wording ("profit", "excluding taxes") to statement line items
    query = rewrite_query(original_question)

    started = time.perf_counter()

    context = retrieve_context(
        query,
        state.chunks,
        state.vector_index,
        state.bm25_index,
        state.reranker,
        state.label_index,
    )

    retrieved = time.perf_counter()
    response = answer_rag_query(query, context)
    answered = time.perf_counter()

    if response.get("error"):
        outcome = "error"
    elif response.get("insufficient_evidence"):
        outcome = "abstained"
    else:
        outcome = "answered"

    record_outcome(outcome)

    # Timings and outcome only: never log the question or the answer here
    logger.info(
        "ask outcome=%s retrieval_ms=%.0f answer_ms=%.0f",
        outcome,
        (retrieved - started) * 1000,
        (answered - retrieved) * 1000,
    )

    if response.get("error"):
        logger.error("answer generation failed")
        raise HTTPException(
            status_code=502,
            detail="Unable to generate an answer. Please try again later.",
        )

    response["question"] = original_question
    response["interpreted_question"] = query

    return response