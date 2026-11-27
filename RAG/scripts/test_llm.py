"""Command-line test for the full RAG pipeline (same retrieval path as main.py).

Usage:
    python test_llm.py --ping               only check that Ollama answers
    python test_llm.py                      run the default question
    python test_llm.py "your question"      run a question of your own
"""

import json
import logging
import sys

import ollama

from rag.explore_dataset import build_pipeline
from rag.generation import MODEL_NAME
from rag.reranking import reranker
from rag.retrieval import retrieve_context, rewrite_query
from rag.validation import answer_rag_query

DEFAULT_QUESTION = "What was JPMorgan's net income in 2024?"


def ping_llm():
    """Quick check that Ollama is running and the model responds."""

    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": "Explain what net income means in one sentence."
            }
        ]
    )

    print(response["message"]["content"])


def run_query(question, pipe):
    """Same steps as the /ask endpoint: rewrite -> retrieve -> generate -> validate."""

    query = rewrite_query(question)

    context = retrieve_context(
        query,
        pipe["chunks"],
        pipe["vector_index"],
        pipe["bm25_index"],
        reranker,
        pipe["label_index"]
    )

    response = answer_rag_query(query, context)
    response["question"] = question
    response["interpreted_question"] = query

    return response


if __name__ == "__main__":

    # Show retrieved chunks and the raw LLM output while testing
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("rag").setLevel(logging.DEBUG)

    if "--ping" in sys.argv:
        ping_llm()
        sys.exit(0)

    question = " ".join(sys.argv[1:]) or DEFAULT_QUESTION

    pipe = build_pipeline()

    print(f"\nQuestion: {question}")
    response = run_query(question, pipe)

    print("\nRAG Response:")
    print(json.dumps(response, indent=2, default=str))