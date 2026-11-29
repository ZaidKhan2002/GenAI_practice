## Architecture

### System overview

```mermaid
flowchart LR
    user([Browser])

    subgraph compose[Docker Compose]
        ui[Streamlit UI<br/>port 8501]
        api[FastAPI + RAG pipeline<br/>port 8000]
        cache[(Model and data cache<br/>rag-hf-cache volume)]
    end

    subgraph host[Host machine]
        ollama[Ollama<br/>qwen3.5:4b]
    end

    hf[Hugging Face<br/>dataset and models]

    user --> ui
    ui -->|HTTP with API key| api
    api -->|port 11434| ollama
    api <--> cache
    hf -.->|downloads| api
```

### Ingestion (at API startup)

```mermaid
flowchart LR
    data[Dataset<br/>pinned revision] --> check[Allowlist and<br/>SHA-256 check]
    check --> chunk[Narrative and<br/>table-row chunks]
    chunk --> embed[Embeddings]
    embed --> faiss[(FAISS index)]
    chunk --> bm25[(BM25 index)]
    chunk --> labels[(Row-label index)]
```

### Question flow (`POST /ask`)

```mermaid
flowchart TD
    q([Question]) --> guard[API checks<br/>size, rate limit, API key, input]
    guard -->|rejected| reject([401, 413, 422 or 429])
    guard --> rewrite[Rewrite query and<br/>build search query]

    rewrite --> sem[FAISS search]
    rewrite --> key[BM25 search]
    sem --> rrf[Reciprocal Rank Fusion]
    key --> rrf
    rrf --> rerank[Cross-encoder rerank]
    rerank --> select[Select consolidated table rows]
    rewrite --> exact[Exact row-label lookup<br/>and scoring]
    select --> context[Context]
    exact --> context

    context --> gate{Context, relevance<br/>and year checks pass?}
    gate -->|no| abstain([200: abstain])
    gate -->|yes| llm[LLM returns JSON<br/>one retry if invalid]
    llm -->|generation failed| failed([502])
    llm -->|insufficient evidence| abstain
    llm --> validate{Validation passes?<br/>evidence, year, row label<br/>calculations done in code}
    validate -->|no| abstain
    validate -->|yes| answer([200: verified answer<br/>with citations])
```