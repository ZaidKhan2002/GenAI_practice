"""Readiness check: is Ollama reachable and is the model installed?"""

import ollama

from rag.generation import MODEL_NAME

_client = ollama.Client(timeout=3)


def check_ollama():
    """Return "ok", "model_missing" or "unreachable"."""

    wanted = MODEL_NAME if ":" in MODEL_NAME else f"{MODEL_NAME}:latest"

    try:
        installed = {m.model for m in _client.list().models}
    except Exception:
        return "unreachable"

    return "ok" if wanted in installed else "model_missing"