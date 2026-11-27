"""End-to-end evaluation: every question in eval_questions.json goes through
the full pipeline (retrieval -> LLM -> validation). Needs Ollama running.

    python run_eval.py                       run everything
    python run_eval.py --only lookup         run one category

Outcomes per question:
    correct  right answer, or a correct abstention
    WRONG    a confident wrong answer, or an answer where it should abstain
    missed   abstained although the question was answerable
    error    the LLM layer failed

Phase 2 gate: WRONG must be 0. "missed" is the work list for Phase 3.
"""

import json
import sys
import time
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from rag.explore_dataset import build_pipeline
from scripts.test_llm import run_query
from rag.validation import normalize_numeric_value

QUESTIONS_FILE = Path(__file__).resolve().parent / "eval_questions.json"
RESULTS_FILE = Path(__file__).resolve().parent / "eval_results.json"
PERCENT_TOLERANCE = Decimal("0.01")

CORRECT, WRONG, MISSED, ERROR = "correct", "WRONG", "missed", "error"
OUTCOMES = (CORRECT, WRONG, MISSED, ERROR)


def score(item, response):
    """Classify one response against the expectation."""

    if response.get("error"):
        return ERROR

    abstained = response.get("insufficient_evidence") is True

    if item["expect"] == "abstain":
        return CORRECT if abstained else WRONG

    if abstained:
        return MISSED

    expected = normalize_numeric_value(item.get("expected_value", item["expect"]))
    actual = normalize_numeric_value(response.get("value"))

    if expected is None or actual is None:
        return WRONG

    tolerance = (
        PERCENT_TOLERANCE
        if item["category"] in ("calculation_percent", "calculation_ratio")
        else Decimal(0)
    )

    return CORRECT if abs(abs(actual) - abs(expected)) <= tolerance else WRONG


def load_json(path, default):
    try:
        with open(path, encoding="utf-8") as file:
            return json.load(file)
    except (FileNotFoundError, ValueError):
        return default


def main():
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None

    questions = load_json(QUESTIONS_FILE, [])
    if only:
        wanted = set(only.split(","))
        questions = [q for q in questions if q["category"] in wanted]

    if not questions:
        sys.exit(f"No questions found in {QUESTIONS_FILE}")

    previous = {r["id"]: r["outcome"] for r in load_json(RESULTS_FILE, [])}

    pipe = build_pipeline()
    results = []
    started = time.time()

    print()
    for item in questions:
        response = run_query(item["question"], pipe)
        outcome = score(item, response)

        results.append({
            "id": item["id"],
            "category": item["category"],
            "question": item["question"],
            "expected": item.get("expected_value", "abstain"),
            "outcome": outcome,
            "answer": response.get("answer"),
            "value": response.get("value"),
            "error": response.get("error"),
            "expected": item.get("expected_value", item["expect"]),
        })

        print(f"[{outcome:<7}] {item['id']} {item['category']:<22} {item['question']}")

    # ---- summary by category ----
    table = defaultdict(lambda: defaultdict(int))
    for r in results:
        table[r["category"]][r["outcome"]] += 1

    print(f"\n{'category':<24}" + "".join(f"{o:>9}" for o in OUTCOMES))
    for category, counts in sorted(table.items()):
        print(f"{category:<24}" + "".join(f"{counts[o]:>9}" for o in OUTCOMES))

    totals = {o: sum(1 for r in results if r["outcome"] == o) for o in OUTCOMES}
    print(f"{'TOTAL':<24}" + "".join(f"{totals[o]:>9}" for o in OUTCOMES))
    print(f"\n{len(results)} questions in {time.time() - started:.0f}s")

    # ---- details for everything that isn't correct ----
    for outcome in (WRONG, MISSED, ERROR):
        bad = [r for r in results if r["outcome"] == outcome]
        if not bad:
            continue
        print(f"\n--- {outcome} ---")
        for r in bad:
            print(f"{r['id']}  {r['question']}")
            print(f"    expected: {r['expected']}   got value: {r['value']}")
            print(f"    answer:   {r['answer']}")
            if r.get("error"):
                print(f"    error:    {r['error']}")

    # ---- changes since the previous full run ----
    changes = [
        (r["id"], previous[r["id"]], r["outcome"])
        for r in results
        if r["id"] in previous and previous[r["id"]] != r["outcome"]
    ]
    if changes:
        print("\n--- changes since last run ---")
        for question_id, before, after in changes:
            print(f"{question_id}: {before} -> {after}")

    # Only a full run replaces the saved results
    if not only:
        with open(RESULTS_FILE, "w", encoding="utf-8") as file:
            json.dump(results, file, indent=2)

    print(f"\nPhase 2 gate (WRONG == 0): {'PASS' if totals[WRONG] == 0 else 'FAIL'}")
    sys.exit(1 if totals[WRONG] else 0)


if __name__ == "__main__":
    main()