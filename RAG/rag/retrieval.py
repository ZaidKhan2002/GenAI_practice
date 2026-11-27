"""Retrieval layer: semantic (FAISS), keyword (BM25), fusion (RRF), query rewriting."""

import re
import logging
import rag.validation as validation

import numpy as np
from rank_bm25 import BM25Okapi

from rag.ingestion import get_sentence_model


logger = logging.getLogger("rag.retrieval")
# ==================================================
# SHARED HELPERS
# ==================================================

def _validate_search_args(query, documents, top_k):
    """Common argument checks for the retrieval functions."""

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string")

    if not documents:
        raise ValueError("No documents available")

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")


def _chunk_fields(doc):
    """The chunk fields every retrieval result carries."""

    return {
        "document_id": doc["document_id"],
        "page": doc["page"],
        "chunk_id": doc["chunk_id"],
        "chunk_type": doc["chunk_type"],
        "chunk_text": doc["chunk_text"],
    }


# ==================================================
# STEP 1: SEMANTIC RETRIEVAL (FAISS)
# ==================================================

def retrieve_chunks(query, index, documents, top_k=5):
    """Retrieve relevant chunks using FAISS semantic similarity."""

    _validate_search_args(query, documents, top_k)

    query_embedding = np.asarray(
        get_sentence_model().encode([query], normalize_embeddings=True),
        dtype="float32"
    )

    if query_embedding.shape[1] != index.d:
        raise ValueError("Query embedding dimension mismatch")

    scores, indices = index.search(query_embedding, min(top_k, index.ntotal))

    results = []

    for score, idx in zip(scores[0], indices[0]):

        # FAISS pads with -1 when fewer than top_k results exist
        if idx < 0 or idx >= len(documents):
            continue

        results.append({"score": float(score), **_chunk_fields(documents[idx])})

    return results


# ==================================================
# STEP 2: TOKENIZATION
# ==================================================

_TOKEN_PATTERN = re.compile(r"\d[\d,]*(?:\.\d+)?|[a-zA-Z]+")


def tokenize_text(text):
    """Lowercase word/number tokens; keeps comma-separated and decimal numbers."""

    if not isinstance(text, str):
        return []

    return _TOKEN_PATTERN.findall(text.lower())


# ==================================================
# STEP 3: BM25 KEYWORD RETRIEVAL
# ==================================================

def create_bm25_index(documents):
    """Create a BM25 index from document chunks."""

    if not documents:
        raise ValueError("No documents provided for BM25 indexing")

    return BM25Okapi([tokenize_text(doc["chunk_text"]) for doc in documents])


def retrieve_bm25(query, bm25_index, documents, top_k=5):
    """Retrieve relevant chunks using BM25 keyword relevance."""

    _validate_search_args(query, documents, top_k)

    tokenized_query = tokenize_text(query)

    # Nothing searchable in the query
    if not tokenized_query:
        return []

    scores = bm25_index.get_scores(tokenized_query)
    top_indices = np.argsort(scores)[::-1][:top_k]

    return [
        {"score": float(scores[idx]), **_chunk_fields(documents[idx])}
        for idx in top_indices
    ]


# ==================================================
# STEP 4: RECIPROCAL RANK FUSION
# ==================================================

def reciprocal_rank_fusion(
    bm25_results,
    semantic_results,
    documents,
    k=60,
    top_k=5
):
    """Combine BM25 and semantic rankings: score = sum of 1 / (k + rank)."""

    if k <= 0 or top_k <= 0:
        raise ValueError("k and top_k must be positive")

    fused_scores = {}

    for ranking in (bm25_results, semantic_results):
        for rank, result in enumerate(ranking, start=1):
            chunk_id = result["chunk_id"]
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0) + 1 / (k + rank)

    document_lookup = {doc["chunk_id"]: doc for doc in documents}

    ranked = sorted(fused_scores.items(), key=lambda item: item[1], reverse=True)

    results = []

    for chunk_id, score in ranked[:top_k]:

        # Skip ids that can't be mapped back to a chunk
        if chunk_id not in document_lookup:
            continue

        results.append(
            {"rrf_score": score, **_chunk_fields(document_lookup[chunk_id])}
        )

    return results


# ==================================================
# STEP 5: QUERY REWRITING
# ==================================================
# Maps everyday wording to the row labels used in the financial statements.
# A hand-maintained list: easy to extend, but it only knows these phrasings.
# Rules run in order; each pattern is compiled once at import time.

_QUERY_REWRITE_SPEC = [
    # "FY2024", "fiscal 2024" -> "2024" (so the year checks can see the year)
    (r"\b(?:FY|fiscal(?:\s+year)?)\s*'?(\d{4})\b", r"\1"),
    # wording variants of the report's own row labels
    (r"\battributable to common (?:share|stock)holders\b",
     "applicable to common stockholders"),
    (r"\btop[- ]?line(?:\s+(?:revenues?|sales))?\b", "total net revenue"),
    (r"\binterest\b.{0,40}?\b(?:after|net of|less)\b.{0,40}?\binterest (?:paid|expense)\b",
     "net interest income"),
    (r"\b(?:set aside|reserved?)\s+(?:for\s+)?credit losses\b",
     "provision for credit losses"),
    # "net income excluding taxes", "profit before tax" -> pre-tax income row
    (
        r"\b(?:net\s+)?(?:income|profit|earnings)\s+"
        r"(?:excluding|before|without)\s+(?:income\s+)?tax(?:es)?(?:\s+expense)?",
        "income before income tax expense",
    ),
    (
        r"\b(?:pre-?tax|before-?tax)\s+(?:net\s+)?(?:income|profit|earnings)",
        "income before income tax expense",
    ),
    # "how much money did JPMorgan make/earn" -> net income
    (
        r"\bhow much (?:money )?did (.+?) (?:make|earn)\b",
        r"what was \1's net income",
    ),
    # profit / earnings / bottom line -> net income
    # (not "earnings per share" or "retained earnings")
    (
        r"\b(?:net\s+)?(?<!retained )(?:profits?|earnings)\b(?!\s+per\s+share)",
        "net income",
    ),
    (r"\bbottom[- ]line\b", "net income"),
    (r"\btotal revenues?\b", "total net revenue"),
]

QUERY_REWRITE_RULES = [
    (re.compile(pattern, re.IGNORECASE), replacement)
    for pattern, replacement in _QUERY_REWRITE_SPEC
]


def rewrite_query(query):
    """Rewrite informal financial wording into statement line-item names."""

    rewritten = query

    for pattern, replacement in QUERY_REWRITE_RULES:
        rewritten = pattern.sub(replacement, rewritten)

    return rewritten

# ==================================================
# STEP 6: FULL RETRIEVAL PIPELINE
# ==================================================
# Shared by main.py (the API) and test_llm.py (the command line), so both
# always retrieve the same way.

CANDIDATES = 50   # chunks kept by each retriever, the fusion step and the reranker
FINAL_K = 5       # chunks that reach the LLM
RRF_K = 60        # reciprocal rank fusion constant

# The LLM answers numeric questions from table chunks only (see
# validation.REQUIRE_TABLE_EVIDENCE), so give it the best table chunks.
# Set to False to send the top FINAL_K chunks regardless of type.
PREFER_TABLE_CONTEXT = True

# Words that describe the CALCULATION the user wants, not the row to look up.
# "increase or decrease" would otherwise match cash-flow rows such as
# "Net increase/(decrease) in cash and due from banks".
_CALCULATION_TRIGGER = re.compile(
    r"\b(?:increase[ds]?|decrease[ds]?|change[ds]?|growth|grew|grows?|"
    r"difference|gap|sum|combined|percent(?:age)?|rise|fall|fell|drop(?:ped)?)\b",
    re.IGNORECASE,
)

_CALCULATION_WORDS = re.compile(
    r"\b(?:by how much|how much|how many|what|did|was|were|is|the|"
    r"increase[ds]?|decrease[ds]?|change[ds]?|growth|grew|grows?|difference|"
    r"gap|sum|combined|between|percent(?:age)?|rise|fall|fell|drop(?:ped)?)\b"
    r"|\bor\b",
    re.IGNORECASE,
)


def build_search_query(query):
    """Keep the words that identify the row; drop the calculation wording.

    "How much did net income increase or decrease from 2023 to 2024?"
        -> "net income from 2023 to 2024"

    Questions without calculation words are returned unchanged. Trade-off: a
    question about a row whose own label contains these words (for example
    "Net increase/(decrease) in cash") is searched without them.
    """

    if not _CALCULATION_TRIGGER.search(query):
        return query

    stripped = _CALCULATION_WORDS.sub(" ", query)
    stripped = re.sub(r"[?.,]", " ", stripped)
    stripped = re.sub(r"\s+", " ", stripped).strip()

    return stripped or query


def select_context(reranked_results, final_k=FINAL_K):
    """Choose the chunks that reach the LLM."""

    if not PREFER_TABLE_CONTEXT:
        return reranked_results[:final_k]

    pool = [c for c in reranked_results if c["chunk_type"] == "table"]

    # Segment tables repeat the consolidated labels with different figures
    if validation.REQUIRE_PRIMARY_STATEMENT:
        pool = [c for c in pool if validation.is_primary_statement(c)]

    # Narrative fallback only if narrative evidence is allowed at all
    if not pool and not validation.REQUIRE_TABLE_EVIDENCE:
        pool = reranked_results

    return pool[:final_k]

# ==================================================
# EXACT ROW LOOKUP
# ==================================================
# When a question names a row label ("net income", "total net revenue"), the
# primary-statement rows with that label are added to the context directly,
# so the answer does not depend on where ranking happens to put them.

MIN_LABEL_WORDS = 2   # single words like "other" or "total" would match too often


def build_label_index(chunks):
    """normalised row label -> primary-statement table chunks with that label."""

    index = {}

    for chunk in chunks:
        label = validation.primary_row_label(chunk)
        if label:
            index.setdefault(label, []).append(chunk)

    return index


def _label_candidates(label_index):
    """Phrase in a question -> the row label it resolves to.

    "noninterest expense" resolves to "total noninterest expense" when that
    row exists, even if a bare "noninterest expense" row exists too (the bare
    one is a sub-line of the total, not the metric people ask about).
    """

    candidates = {label: label for label in label_index}

    for label in label_index:
        if label.startswith("total "):
            candidates[label[len("total "):]] = label

    return candidates


def find_question_labels(query, label_index):
    """Row labels the question names, without counting a label twice.

    "difference between net income and net income applicable to common
    stockholders" -> both labels. The longest phrase claims its words first,
    so "net income" is not also found inside "net income applicable to ...".
    """

    candidates = _label_candidates(label_index)
    text = f" {validation.label_key(query)} "
    found = []

    for phrase in sorted(candidates, key=len, reverse=True):

        if len(phrase.split()) < MIN_LABEL_WORDS:
            continue

        needle = f" {phrase} "
        position = text.find(needle)

        if position == -1:
            continue

        found.append(candidates[phrase])

        # Mask every occurrence (same length) so shorter phrases can't match inside
        while position != -1:
            text = (
                text[:position] + " " + "#" * len(phrase) + " "
                + text[position + len(needle):]
            )
            position = text.find(needle)

    return list(dict.fromkeys(found))

def exact_label_chunks(query, label_index):
    """Primary-statement rows for every row label the question names."""

    chunks = []

    for label in find_question_labels(query, label_index):
        chunks.extend(label_index[label])

    return chunks


def retrieve_context(
    query, chunks, vector_index, bm25_index, reranker_model, label_index=None
):
    """Hybrid retrieval -> rerank -> pick the chunks for the LLM.

    `query` is the full question (the LLM still gets it). Retrieval and
    reranking use a search query without the calculation wording. Rows whose
    label the question names are added first.
    """

    # Imported here so that importing this module (for example from
    # explore_dataset.py) doesn't load the cross-encoder model.
    from rag.reranking import rerank_results

    search_query = build_search_query(query)
    logger.debug("search query: %r", search_query)

    semantic_results = retrieve_chunks(
        search_query, vector_index, chunks, top_k=CANDIDATES
    )

    bm25_results = retrieve_bm25(
        search_query, bm25_index, chunks, top_k=CANDIDATES
    )

    fused_results = reciprocal_rank_fusion(
        bm25_results,
        semantic_results,
        chunks,
        k=RRF_K,
        top_k=CANDIDATES
    )

    # Rerank all candidates so there are enough table chunks to choose from
    reranked_results = rerank_results(
        search_query, fused_results, reranker_model, top_k=CANDIDATES
    )

    table_count = sum(1 for c in reranked_results if c["chunk_type"] == "table")
    logger.debug(
        "candidate pool: %d chunks, %d of them tables",
        len(reranked_results), table_count
    )

    context = select_context(reranked_results)

    exact = exact_label_chunks(query, label_index) if label_index else []

    if exact:
        # Score the exact rows against the question like any other chunk, so
        # the relevance gate judges them too. Unscored rows made the gate look
        # only at the weaker ranked chunks.
        exact = rerank_results(search_query, exact, reranker_model, top_k=len(exact))
        exact = [dict(c, exact_label=True) for c in exact]
        exact_ids = {c["chunk_id"] for c in exact}
        context = exact + [c for c in context if c["chunk_id"] not in exact_ids]
        logger.debug("exact-label rows added: %s", [c["chunk_id"] for c in exact])

    for chunk in context:
        score = chunk.get("cross_encoder_score")
        logger.debug(
            "context: %-40s %-9s page=%-4s score=%s",
            chunk["chunk_id"],
            chunk["chunk_type"],
            chunk["page"],
            f"{score:.3f}" if score is not None else "exact-label",
        )

    return context