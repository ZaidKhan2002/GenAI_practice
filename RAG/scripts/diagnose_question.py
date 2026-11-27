"""Find where a question fails: retrieval, context selection, LLM or validation.

Usage:
    python diagnose_question.py "question" "Expected row label" ["Another label" ...]
    python diagnose_question.py ... --verbose     (also show the pipeline's debug logs)
"""

import contextlib
import io
import logging
import sys
from RAG.rag.validation import MIN_RELEVANCE_SCORE

verbose = "--verbose" in sys.argv
raw = "--raw" in sys.argv
args = [a for a in sys.argv[1:] if a not in ("--verbose", "--raw")]

if len(args) < 2:
    sys.exit('Usage: python diagnose_question.py "question" "Expected row label" [...]')

question, labels = args[0], args[1:]

# Warnings (rejected attempts, year/evidence mismatches) stay visible because
# they explain failures; the verbose DEBUG chatter is only shown on request.
logging.basicConfig(level=logging.WARNING, format="  ! %(name)s: %(message)s")
logging.getLogger("rag").setLevel(logging.DEBUG if verbose else logging.WARNING)
if raw:
    logging.getLogger("rag.generation").setLevel(logging.DEBUG)   # model JSON only


@contextlib.contextmanager
def quiet():
    """Hide progress bars and model-loading chatter (unless --verbose)."""

    if verbose:
        yield
        return

    buffer = io.StringIO()

    try:
        with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
            yield
    except Exception:
        print(buffer.getvalue())   # show what was hidden if something crashed
        raise


with quiet():
    from rag.explore_dataset import build_pipeline
    from rag.generation import MODEL_ABSTENTION_MESSAGE
    from rag.reranking import reranker, rerank_results
    from rag.retrieval import (
        CANDIDATES,
        RRF_K,
        build_search_query,
        reciprocal_rank_fusion,
        retrieve_bm25,
        retrieve_chunks,
        rewrite_query,
        select_context,
        retrieve_context
    )
    from rag.validation import (
        _norm_label,
        _table_row_facts,
        answer_rag_query,
        is_primary_statement,
    )

    pipe = build_pipeline()

chunks = pipe["chunks"]

with quiet():
    query = rewrite_query(question)
    search_query = build_search_query(query)

    semantic = retrieve_chunks(search_query, pipe["vector_index"], chunks, top_k=CANDIDATES)
    bm25 = retrieve_bm25(search_query, pipe["bm25_index"], chunks, top_k=CANDIDATES)
    fused = reciprocal_rank_fusion(bm25, semantic, chunks, k=RRF_K, top_k=CANDIDATES)
    reranked = rerank_results(search_query, fused, reranker, top_k=CANDIDATES)
    context = retrieve_context(
        query, chunks, pipe["vector_index"], pipe["bm25_index"],
        reranker, pipe["label_index"],
    )

top_scores = [c["cross_encoder_score"] for c in context if "cross_encoder_score" in c]
print(
    f"\nTop relevance score: {max(top_scores):.3f}   (gate threshold: {MIN_RELEVANCE_SCORE})"
    if top_scores else "\nNo scored chunks in context"
)


def rank(results, chunk_id):
    for position, result in enumerate(results, start=1):
        if result["chunk_id"] == chunk_id:
            return str(position)
    return "-"


def row_label(chunk):
    facts = _table_row_facts(chunk)
    return facts[0] if facts else chunk["chunk_type"]


print(f"\nQuestion:     {question}")
print(f"Search query: {search_query}")

missing = []

for label in labels:
    rows = [
        c for c in chunks
        if _table_row_facts(c)
        and _norm_label(_table_row_facts(c)[0]) == _norm_label(label)
        and is_primary_statement(c)
    ]

    print(f"\nExpected row: {label}  ({len(rows)} consolidated row(s) in the index)")
    print(f"  {'chunk':<34}{'semantic':>9}{'bm25':>6}{'fused':>7}{'rerank':>8}{'context':>9}")

    in_context_any = False

    for c in rows:
        in_context = any(x["chunk_id"] == c["chunk_id"] for x in context)
        in_context_any = in_context_any or in_context
        print(
            f"  {c['chunk_id']:<34}{rank(semantic, c['chunk_id']):>9}"
            f"{rank(bm25, c['chunk_id']):>6}{rank(fused, c['chunk_id']):>7}"
            f"{rank(reranked, c['chunk_id']):>8}{'YES' if in_context else 'no':>9}"
        )

    if not in_context_any:
        missing.append(label)

print(f"\nContext sent to the LLM ({len(context)} chunks):")
for number, c in enumerate(context, start=1):
    print(f"  {number}. p{c['page']:<4} {row_label(c)}")

# Run the LLM and the validators
with quiet():
    response = answer_rag_query(query, context)

answer = response.get("answer")

if response.get("error"):
    verdict = f"LLM CALL FAILED: {response['error']}"
elif not response.get("insufficient_evidence"):
    verdict = f"ANSWERED: {answer}   (value: {response.get('value')})"
elif missing:
    verdict = "ABSTAINED: the expected row never reached the LLM -> RETRIEVAL problem"
elif answer == MODEL_ABSTENTION_MESSAGE:
    verdict = "ABSTAINED by the LLM although the expected row was in the context"
else:
    verdict = f"ABSTAINED by code: {answer}"

print("\n" + "=" * 70)
print("VERDICT:", verdict)

if missing and not response.get("insufficient_evidence"):
    print("NOTE: expected row(s) not in context:", ", ".join(missing))

print("=" * 70)

if not verbose:
    print("(add --verbose to see the raw model output and debug logs)")