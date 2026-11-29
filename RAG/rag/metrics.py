"""In-memory metrics for /ask. They reset whenever the API restarts."""

import math
import threading
import time
from collections import Counter, deque

_lock = threading.Lock()
_started = time.monotonic()
_statuses = Counter()
_outcomes = Counter()
_durations = deque(maxlen=100)   # most recent pipeline requests


def record_request(path, status, duration_ms):
    """Count /ask responses by status code."""

    if path != "/ask":
        return

    with _lock:
        _statuses[str(status or "no_response")] += 1

        # Skip quick rejections (401, 422, 429), which would hide slow answers
        if status in (200, 502):
            _durations.append(duration_ms)


def record_outcome(outcome):
    """Count "answered", "abstained" or "error"."""

    with _lock:
        _outcomes[outcome] += 1


def snapshot():
    with _lock:
        recent = sorted(_durations)
        statuses = dict(_statuses)
        outcomes = dict(_outcomes)

    latency = {"samples": len(recent), "average": None, "p95": None, "max": None}

    if recent:
        latency["average"] = round(sum(recent) / len(recent))
        latency["p95"] = round(recent[math.ceil(0.95 * len(recent)) - 1])
        latency["max"] = round(recent[-1])

    return {
        "uptime_seconds": round(time.monotonic() - _started),
        "ask_requests_by_status": statuses,
        "ask_outcomes": outcomes,
        "ask_latency_ms": latency,
    }