from rag.explore_dataset import build_pipeline
from rag.reranking import reranker
from rag.retrieval import retrieve_context, rewrite_query

IN_SCOPE = [
    "What was JPMorgan's net income in 2024?",
    "What was JPMorgan's total revenue in 2024?",
    "What was JPMorgan's total assets in 2024?",
    "How much money did JPMorgan make in 2024?",
    "What was JPMorgan's profit in 2024?",
    "How much did net income increase or decrease from 2023 to 2024?",
    "What was the percentage change in net income from 2023 to 2024?",
]

OUT_OF_SCOPE = [
    "Hi",
    "Hello, how are you?",
    "What is Apple's net income in 2024?",
    "What was Tesla's stock price on December 1, 2024?",
    "Who won the 2024 US presidential election?",
    "Tell me a joke",
    "What is the capital of France?",
]


def top_score(question, pipe):
    query = rewrite_query(question)
    context = retrieve_context(
        query, pipe["chunks"], pipe["vector_index"], pipe["bm25_index"], reranker
    )
    return max(c["cross_encoder_score"] for c in context) if context else float("-inf")


pipe = build_pipeline()

for label, questions in (("IN SCOPE", IN_SCOPE), ("OUT OF SCOPE", OUT_OF_SCOPE)):
    print(f"\n{label}")
    scores = []
    for q in questions:
        s = top_score(q, pipe)
        scores.append(s)
        print(f"  {s:8.3f}  {q}")
    print(f"  -> lowest {min(scores):.3f}, highest {max(scores):.3f}")