# Finance RAG

Question answering over JPMorgan Chase's 2024 annual report, using a local LLM.

The design rule: **the LLM only picks figures.** Code checks each figure against the retrieved statement rows and does the arithmetic. If an answer can't be verified, the system abstains.

## Features

- **Hybrid retrieval:** FAISS (semantic) and BM25 (keyword), combined with Reciprocal Rank Fusion and reranked by a cross-encoder
- **Table-aware chunks:** supported financial table rows become self-describing chunks
- **Verified answers:** metric, year and value must match a row in a consolidated statement
- **Calculations in code:** addition, subtraction, percentage change and "percentage of"
- **Citations:** built from verified evidence, with document ID and page
- **API and UI:** FastAPI and Streamlit, run together with Docker Compose
- **Operations:** request IDs, request logs, readiness check and basic metrics

**Stack:** Python 3.10, FastAPI, Streamlit, FAISS, rank-bm25, sentence-transformers, Ollama, Docker

| Purpose | Model |
|---|---|
| Embeddings | `all-MiniLM-L6-v2` |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Generation | `qwen3.5:4b` (Ollama) |

## Architecture

<!-- Architecture diagram goes here -->

## How it works

### Ingestion (at startup)

1. Load the report's pages from [`vidore/vidore_v3_finance_en`](https://huggingface.co/datasets/vidore/vidore_v3_finance_en) at a pinned revision.
2. Check the document allowlist and a SHA-256 hash of the page content. Startup fails if the check fails.
3. Split narrative text into 300-word chunks with a 50-word overlap. Turn rows of supported tables (with year column headers) into separate chunks.
4. Embed the chunks and build the FAISS, BM25 and row-label indexes in memory.

In a tested run, this produced 1,235 chunks from 437 pages.

### Answering a question

1. **Rewrite:** hand-written rules map everyday wording to statement terms (for example, "bottom line" to "net income").
2. **Search query:** calculation words such as "increase" are removed for retrieval and reranking. The LLM still receives the full rewritten question.
3. **Retrieve:** FAISS and BM25 each return up to 50 candidates. RRF (`k=60`) combines them, keeping 50.
4. **Rerank and select:** the cross-encoder scores the candidates. Up to 5 table chunks from consolidated statements are selected.
5. **Exact rows:** if the question names a row label of two or more words (including a "total ..." label without "total"), the matching consolidated rows are added. The context can then exceed 5 chunks.
6. **Early abstention:** the system skips the LLM if nothing is retrieved, the best relevance score is below `2.0`, or a requested year is absent from the context.
7. **Generate:** the model returns JSON at temperature 0. An invalid response gets one retry.
8. **Validate:** see below.

### Validation

- Figures must come from consolidated statement table rows. Narrative text and tables without a "Consolidated" title are not accepted as evidence.
- The answer's metric must be a row named in the question.
- The answer must use the requested year or years.
- For calculations, each figure and its cited page are checked. Code computes the result.
- For single values, evidence and citations are rebuilt from the verified row.
- An answer is rejected if retrieved consolidated rows disagree on a figure it uses.
- When the model abstains, its explanation is replaced with a fixed message.

## Project structure

```text
RAG/
├── main.py                  # FastAPI app
├── streamlit_app.py         # Streamlit UI
├── rag/
│   ├── explore_dataset.py   # Data loading, integrity checks, pipeline builder
│   ├── ingestion.py         # Cleaning, chunking, embeddings, FAISS index
│   ├── retrieval.py         # Query rewriting, BM25, RRF, context selection
│   ├── reranking.py         # Cross-encoder reranking
│   ├── generation.py        # Prompt, Ollama call, response parsing
│   ├── validation.py        # Evidence checks and calculations
│   ├── health.py            # Ollama and model readiness
│   ├── metrics.py           # In-memory metrics
│   └── observability.py     # Request IDs, logging, error fallback
├── evals/                   # Question set, evaluation and calibration scripts
├── tests/                   # Security, integrity and pipeline checks
├── scripts/test_llm.py      # Command-line runner, also used by the evaluation
├── Dockerfile
├── compose.yaml
├── requirements.txt         # Pinned direct dependencies
├── constraints.txt          # Version constraints from the tested environment
└── .env.example
```

## Setup

### Prerequisites

- [Ollama](https://ollama.com) installed and running on the host
- Docker with Compose (for the Docker setup)
- Python 3.10 (for local runs; tested with 3.10.2)

The project was developed on an Apple Silicon Mac. Other platforms have not been tested.

```bash
git clone https://github.com/ZaidKhan2002/GenAI_practice.git
cd GenAI_practice/RAG

ollama pull qwen3.5:4b
cp .env.example .env
openssl rand -hex 32     # paste the output into .env as RAG_API_KEY
```

### Run with Docker

```bash
docker compose up --build -d
docker compose ps        # wait until both services are healthy
```

| Service | Address |
|---|---|
| UI | http://127.0.0.1:8501 |
| API documentation | http://127.0.0.1:8000/docs |

The first start downloads the data and models. Every API start creates the embeddings again, so it takes a while to become ready. Downloads are cached in the `rag-hf-cache` volume.

```bash
docker compose logs -f api    # follow startup or request logs
docker compose down           # stop (keeps the cache volume)
```

After code changes, run `docker compose up --build -d` again.

### Run locally

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -c constraints.txt
```

In two terminals, activate `.venv` and load the configuration:

```bash
source .venv/bin/activate
set -a; source .env; set +a
```

Then run one command in each:

```bash
python -m uvicorn main:app
python -m streamlit run streamlit_app.py
```

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `RAG_API_KEY` | none (required) | API key, at least 32 characters |
| `OLLAMA_HOST` | Ollama client default | Ollama address. Compose sets it to `host.docker.internal:11434` |
| `RAG_MODEL` | `qwen3.5:4b` | Generation model |
| `RAG_API_URL` | `http://127.0.0.1:8000` | API address used by the UI. Compose sets it to `http://api:8000` |
| `RATE_LIMIT_PER_MINUTE` | `10` | `/ask` limit per client IP |
| `RAG_DEBUG` | `0` | `1` enables debug logs, which can include questions and model output. Use locally only |

## API

| Endpoint | API key | Purpose |
|---|---|---|
| `POST /ask` | Yes | Answer a question |
| `GET /health` | No | The API process is responding |
| `GET /ready` | No | Ollama is reachable and the model is installed (200 or 503) |
| `GET /metrics` | Yes | Request counts, outcomes and latency |

With `RAG_API_KEY` loaded in your shell:

```bash
curl http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $RAG_API_KEY" \
  -d '{"question": "What was net income in 2024?"}'
```

An example of the main response fields:

```json
{
  "answer": "Net income in 2024: 58,471 million",
  "metric": "Net income",
  "value": "58,471",
  "year": 2024,
  "unit": "millions",
  "sources": [{"document_id": "jpmorgan_chase_2024", "page": 175}],
  "insufficient_evidence": false
}
```

| Status | Meaning |
|---|---|
| 200 | Verified answer, or abstention (`insufficient_evidence: true`) |
| 401 | Missing or wrong API key |
| 413 | Request body over 8 KB |
| 422 | Invalid request |
| 429 | Rate limit reached |
| 500 | Unexpected error |
| 502 | Answer generation failed (for example, Ollama is unavailable) |

## Evaluation

The end-to-end set has 55 questions, including questions that should be refused.

| Correct | Missed | Wrong | Errors |
|---|---|---|---|
| 54 | 1 (`q51`) | 0 | 0 |

- **Correct:** the right value, or a correct abstention
- **Missed:** abstained on an answerable question
- **Wrong:** a wrong value, or an answer where it should abstain

**How to read these results:**

- This is a development set, not an independent benchmark. Questions `q37`–`q55` were added as held-out questions. The first full run with them had 3 wrong and 2 missed, and the system was then improved using those failures.
- Scoring compares the numeric value, ignoring its sign. It does not check the metric, year, citation or increase/decrease wording. Percentage and ratio answers allow a difference of 0.01.
- The results apply to this report, model and question set.

```bash
python -m evals.run_eval                  # all questions
python -m evals.run_eval --only lookup    # one category
```

Run it locally with Ollama running. A full run inside Docker took about 2 hours and heavily loaded the development machine, so it is not recommended as a routine check there.

`evals/evaluation.py` evaluates retrieval separately, using metrics such as recall, MRR, precision and nDCG.

## Tests

| File in `tests/` | Focus |
|---|---|
| `test_document_integrity.py` | Document allowlist and content integrity |
| `test_poisoned_chunks.py` | Manipulated content in retrieved chunks |
| `security_tests.py` | Prompt injection attempts |
| `test_pipeline_checks.py` | Pipeline checks |

## Security

- API key comparison in constant time
- In-memory rate limit, which also counts failed key attempts
- Request size limit; questions limited to 3–500 characters; control characters and unknown fields rejected
- Validation errors don't repeat the submitted input
- The prompt marks questions and document text as untrusted and escapes angle brackets
- Pinned dataset revision, document allowlist and content hash
- Container runs as a non-root user; Compose publishes ports on `127.0.0.1` only
- `.env` is excluded from Git and the Docker image

Prompt instructions alone don't prevent prompt injection. Output validation reduces the risk but does not remove it.

## Reliability and monitoring

- Each response includes an `X-Request-ID` that matches its log lines.
- `/ask` logs record the outcome and timings. With debug off, the request and `/ask` summary lines don't include the question or answer.
- Unexpected errors return a generic 500 response.
- Each Ollama generation call has a 120-second client timeout. One request can make two attempts.
- Docker health checks use `/health`, so they don't show whether Ollama is available. Use `/ready` for that.
- Compose rotates logs (3 files of 10 MB per service).

## Limitations

- **One report:** only JPMorgan Chase's 2024 annual report is supported.
- **Narrow scope:** numeric answers rely on consolidated statement tables. Narrative and business-segment questions are not supported as verified answers.
- **Wording:** the question must resolve to a supported row label. Query rewriting only knows the phrasings in its rules.
- **Table parsing:** only the supported table layout with year headers becomes row chunks.
- **Calculations:** they use exactly two whole-number figures.
- **Poisoned data:** validation checks that a figure matches the retrieved text, not that the text is true. In a test where only a fake table was supplied, the system returned the fake value (999,000). The integrity check protects the normal data-loading path.
- **Speed:** one measured request took about 43.5 seconds. This is a single sample, not a benchmark. The UI times out after 120 seconds.
- **Local use:** the UI has no login and calls the API with its own key. All UI users share one rate limit. The setup has no TLS and is not ready for public deployment.
- **State:** rate limits and metrics are per process and reset on restart. There are no alerts or metric history.

## Future improvements

- Evaluate on new questions that aren't used for tuning
- Score metric, year, sign and citations in the evaluation
- Cache embeddings to shorten startup
- Add a small, fast test suite and run it in CI
- Support more table layouts and more reports
- Upgrade from Python 3.10, which has reached its scheduled end of support