"""Logic tests for the validation layer. No server, models or Ollama needed:
the LLM is replaced by canned responses.

    python scratch_check.py             run all tests, print a summary
    python scratch_check.py --verbose   also show the pipeline's log output

Every test_* function below also works with pytest (pytest scratch_check.py).
"""

import copy
import json
import logging
import sys
from decimal import Decimal

import rag.validation as validation
from rag.generation import parse_model_response
from rag.retrieval import (
    build_label_index,
    find_question_labels,
    rewrite_query,
    select_context,
    build_search_query,
    exact_label_chunks
)
from rag.validation import (
    answer_rag_query,
    chunk_supports,
    compute_percent_change,
    has_year_evidence,
    label_key
)

if "--verbose" not in sys.argv:
    logging.disable(logging.CRITICAL)


# ==================================================
# FIXTURES
# ==================================================

DOC = "jpmorgan_chase_2024"

Q_NET_INCOME = "What was JPMorgan's net income in 2024?"
Q_NET_INCOME_2025 = "What was JPMorgan's net income in 2025?"
Q_CHANGE = "How much did net income increase or decrease from 2023 to 2024?"
Q_RATIO = "What percentage of total net revenue was consumed by noninterest expense in 2024?"
Q_INTEREST = "What percentage of interest income was paid out as interest expense in 2024?"
Q_UNCLEAR = "Compare total noninterest expense with total net revenue in 2024."


def make_table_chunk(chunk_id, metric, values, page=174,
                     statement="Consolidated statements of income"):
    """A table chunk in the format ingestion.create_table_chunks produces."""

    value_lines = "".join(f"{year}: {value}\n" for year, value in values.items())

    return {
        "document_id": DOC,
        "page": page,
        "chunk_id": f"{DOC}_{chunk_id}",
        "chunk_type": "table",
        "chunk_text": (
            f"Document: {DOC}\nPage: {page}\n"
            f"Statement: {statement}\n"
            "Reporting period: Year ended December 31, (in millions)\n"
            f"Metric: {metric}\n"
            f"{value_lines}"
        ),
    }


def make_narrative_chunk(chunk_id, text, page):
    return {
        "document_id": DOC,
        "page": page,
        "chunk_id": f"{DOC}_{chunk_id}",
        "chunk_type": "narrative",
        "chunk_text": text,
    }


# Consolidated statement rows
NET_INCOME = make_table_chunk("p174_t22", "Net income",
                              {2024: "58,471", 2023: "49,552"})
NET_INCOME_COMMON = make_table_chunk(
    "p174_t23", "Net income applicable to common stockholders", {2024: "56,868"})
EXPENSE = make_table_chunk("p174_t19", "Total noninterest expense", {2024: "91,797"})
REVENUE = make_table_chunk("p174_t11", "Total net revenue", {2024: "177,556"})
INTEREST_INCOME = make_table_chunk("p174_t8", "Interest income", {2024: "193,933"})
INTEREST_EXPENSE = make_table_chunk("p174_t9", "Interest expense", {2024: "101,350"})

# Same label, different table: a business-segment figure (page 79)
SEGMENT_NET_INCOME = make_table_chunk(
    "p79_t32", "Net income", {2024: "24,846", 2023: "20,272"},
    page=79, statement="Selected income statement")

# Narrative text: a segment figure in prose, and a mention of a future year
NARRATIVE_SEGMENT = make_narrative_chunk(
    "p76_n0", "Net income in 2023 for the segment was $17.6 billion.", page=76)
OUTLOOK = make_narrative_chunk(
    "p10_n0", "Management expects growth in 2025.", page=10)

Q_PERCENT = "What was the percentage change in net income from 2023 to 2024?"
Q_GROWTH = "What was the growth in net income from 2023 to 2024?"
Q_RATIO_PLURAL = "What percentage of total net revenue was consumed by noninterest expenses in 2024?"
Q_Q40 = "How much did JPMorgan generate from interest after accounting for interest paid in 2024?"

NET_INTEREST_INCOME = make_table_chunk(
    "p174_t10", "Net interest income", {2024: "92,583", 2023: "89,267"})
# The q51 failure: a bare "Noninterest expense" row next to "Total noninterest expense"
ODD_EXPENSE = make_table_chunk("p174_t18", "Noninterest expense", {2024: "51,357"})


def test_search_query_strips_calculation_wording():
    """search query: gap / sum / grow wording is removed, row labels kept"""
    gap = build_search_query(
        "What was the gap between total net revenue and total noninterest "
        "expense in 2024?")
    grow = build_search_query(
        "By how much did net interest income grow from 2023 to 2024?")
    assert "gap" not in gap and "total net revenue" in gap, gap
    assert "grow" not in grow and "net interest income" in grow, grow

def test_wrong_row_for_named_metric_abstains():
    """guard: question names 'net income', answer is for another row -> abstain"""
    exact = dict(NET_INCOME, exact_label=True)
    r = run(
        single_response(metric="Net income applicable to common stockholders",
                        value="56,868", supporting_evidence=[]),
        [exact, NET_INCOME_COMMON], Q_NET_INCOME,
    )
    assert abstained(r), r


def test_sloppy_model_evidence_ignored_when_metric_matches_question():
    """guard: the model's own evidence labels don't matter if the asked row is answered"""
    exact = dict(NET_INCOME, exact_label=True)
    r = run(
        single_response(supporting_evidence=[ev("Operating activities Net income", "58,471")]),
        [exact], Q_NET_INCOME,
    )
    assert not abstained(r) and r.get("value") == "58,471", r


# ==================================================
# RESPONSE BUILDERS AND RUNNER
# ==================================================

def ev(metric, value, year=2024, page=174):
    """One supporting_evidence item."""
    return {"metric": metric, "value": value, "year": year,
            "document_id": DOC, "page": page}


def ni(value, year, page=174):
    """Shortcut: a Net income evidence item."""
    return ev("Net income", value, year, page)


def single_response(**overrides):
    """A single-value LLM response (net income 2024 by default)."""

    base = {
        "answer": "model answer", "metric": "Net income", "value": "58,471",
        "year": 2024, "unit": "$ millions",
        "sources": [{"document_id": DOC, "page": 174}],
        "supporting_evidence": [ni("58,471", 2024)],
        "calculation": {"operation": None, "result": None},
        "insufficient_evidence": False, "error": None,
    }
    base.update(overrides)

    return base


def calc_response(operation, result=None, evidence=None, **overrides):
    """A calculation LLM response (net income 2024 vs 2023 by default)."""

    if evidence is None:
        evidence = [ni("58,471", 2024), ni("49,552", 2023)]

    return single_response(
        value="8,919",
        supporting_evidence=evidence,
        calculation={"operation": operation, "result": result},
        **overrides,
    )


def run(response, chunks, question):
    """Run answer_rag_query like production: exact-label rows are flagged first."""

    index = build_label_index(chunks)
    exact = [dict(c, exact_label=True) for c in exact_label_chunks(question, index)]
    exact_ids = {c["chunk_id"] for c in exact}
    context = exact + [c for c in chunks if c["chunk_id"] not in exact_ids]

    validation.generate_answer = lambda prompt: copy.deepcopy(response)

    return answer_rag_query(question, context)


def abstained(result):
    return result.get("insufficient_evidence") is True


# ==================================================
# QUERY REWRITING
# ==================================================

def test_rewrite_excluding_taxes():
    """rewrite: 'excluding taxes' -> pre-tax income row"""
    assert (
        rewrite_query("What was JPMorgan's net income excluding taxes in 2024?")
        == "What was JPMorgan's income before income tax expense in 2024?"
    )


def test_rewrite_profit():
    """rewrite: profit -> net income"""
    assert (
        rewrite_query("What was JPMorgan's profit in 2024?")
        == "What was JPMorgan's net income in 2024?"
    )


def test_rewrite_retained_earnings_untouched():
    """rewrite: retained earnings left alone"""
    assert "retained earnings" in rewrite_query("What were retained earnings in 2024?")


# ==================================================
# NUMBERS, YEARS AND EVIDENCE MATCHING
# ==================================================

def test_percent_change_math():
    """percent change: 58,471 vs 49,552 = 18.00"""
    assert compute_percent_change([58471, 49552], [2024, 2023]) == Decimal("18.00")


def test_year_check_all_years_present():
    """year check: passes when every requested year is in the context"""
    assert has_year_evidence(Q_CHANGE, [NET_INCOME])


def test_year_check_missing_year():
    """year check: fails when any requested year is missing"""
    assert not has_year_evidence("Net income from 2023 to 2030?", [NET_INCOME])


def test_chunk_supports_right_year():
    """chunk_supports: right year"""
    assert chunk_supports(NET_INCOME, "Net income", 2024, Decimal(58471))


def test_chunk_supports_wrong_year():
    """chunk_supports: value under the wrong year rejected"""
    assert not chunk_supports(NET_INCOME, "Net income", 2023, Decimal(58471))


def test_chunk_supports_rejects_narrative():
    """chunk_supports: narrative figure rejected"""
    assert not chunk_supports(NARRATIVE_SEGMENT, "Net income", 2023, Decimal("17.6"))


def test_chunk_supports_rejects_segment_table():
    """chunk_supports: segment table figure rejected"""
    assert not chunk_supports(SEGMENT_NET_INCOME, "Net income", 2024, Decimal(24846))


# ==================================================
# CALCULATIONS (add / subtract / percent_change)
# ==================================================

def test_subtract_increase():
    """subtract: 8,919 increase"""
    r = run(calc_response("subtract"), [NET_INCOME], Q_CHANGE)
    assert r.get("value") == "8,919" and "increase" in r["answer"], r



def test_wrong_model_arithmetic_corrected():
    """subtract: wrong model arithmetic corrected by code"""
    r = run(calc_response("subtract", "9,999"), [NET_INCOME], Q_CHANGE)
    assert r.get("value") == "8,919" and r.get("arithmetic_corrected") is True, r


def test_calc_narrative_figure_abstains():
    """calculation: narrative '$17.6 billion' evidence abstains"""
    r = run(
        calc_response(
            "subtract",
            evidence=[ni("$17.6 billion", 2023, page=76), ni("58,471", 2024)],
            sources=[{"document_id": DOC, "page": 76}],
        ),
        [NET_INCOME, NARRATIVE_SEGMENT], Q_CHANGE,
    )
    assert abstained(r), r


def test_calc_wrong_year_value_abstains():
    """calculation: a value listed under the wrong year abstains"""
    r = run(
        calc_response("subtract",
                      evidence=[ni("58,471", 2023), ni("49,552", 2024)]),
        [NET_INCOME], Q_CHANGE,
    )
    assert abstained(r), r


def test_calc_wrong_page_abstains():
    """calculation: evidence cited to a wrong page abstains"""
    r = run(
        calc_response("subtract",
                      evidence=[ni("58,471", 2024, page=999),
                                ni("49,552", 2023, page=999)]),
        [NET_INCOME], Q_CHANGE,
    )
    assert abstained(r), r


# ==================================================
# SINGLE VALUES
# ==================================================

def test_single_value_passes():
    """single value: verified answer passes"""
    r = run(single_response(), [NET_INCOME], Q_NET_INCOME)
    assert not abstained(r) and r.get("value") == "58,471", r


def test_invented_value_abstains():
    """single value: invented figure abstains (what a successful injection would give)"""
    r = run(single_response(value="60,000", supporting_evidence=[ni("60,000", 2024)]),
            [NET_INCOME], Q_NET_INCOME)
    assert abstained(r), r


def test_answer_text_rebuilt():
    """single value: injected answer text is replaced by verified fields"""
    r = run(single_response(answer="Net income was 1 trillion dollars"),
            [NET_INCOME], Q_NET_INCOME)
    assert "trillion" not in r.get("answer", "") and "58,471" in r.get("answer", ""), r


def test_valid_answer_gets_rebuilt_sources():
    """single value: sources rebuilt from the verified row"""
    r = run(single_response(), [NET_INCOME], Q_NET_INCOME)
    assert not abstained(r) and r.get("sources") == [{"document_id": DOC, "page": 174}], r


def test_no_model_evidence_is_rebuilt():
    """single value: missing model evidence is rebuilt from the verified row"""
    r = run(single_response(supporting_evidence=[], sources=[]),
            [NET_INCOME], Q_NET_INCOME)
    assert (
        r.get("value") == "58,471"
        and r["supporting_evidence"][0]["page"] == 174
        and r["sources"] == [{"document_id": DOC, "page": 174}]
    ), r


def test_wrong_year_model_evidence_replaced():
    """single value: model's wrong-year evidence replaced by the verified row"""
    r = run(single_response(supporting_evidence=[ni("49,552", 2023)]),
            [NET_INCOME], Q_NET_INCOME)
    assert r.get("value") == "58,471" and r["supporting_evidence"][0]["year"] == 2024, r


def test_wrong_evidence_page_replaced():
    """single value: wrong evidence page replaced by the verified page"""
    r = run(single_response(sources=[],
                            supporting_evidence=[ni("58,471", 2024, page=999)]),
            [NET_INCOME], Q_NET_INCOME)
    assert r["sources"] == [{"document_id": DOC, "page": 174}], r


def test_answer_vs_evidence_metric_mismatch_abstains():
    """single value: answer metric differs from the evidence's metric -> abstain"""
    r = run(
        single_response(metric="Net income applicable to common stockholders",
                        value="56,868",
                        supporting_evidence=[ni("58,471", 2024)]),
        [NET_INCOME, NET_INCOME_COMMON], Q_NET_INCOME,
    )
    assert abstained(r), r


def test_wrong_year_answer_abstains():
    """single value: asked for 2025, answered for 2024 -> abstain"""
    r = run(single_response(), [NET_INCOME, OUTLOOK], Q_NET_INCOME_2025)
    assert abstained(r), r


# ==================================================
# PARSER
# ==================================================

def test_abstention_text_not_passed_through():
    """parser: the model's abstention text (unverified figures) is not returned"""
    parsed = parse_model_response(json.dumps({
        "answer": "Net income was $1 trillion and cash was $ (28,160) million",
        "metric": None, "value": None, "year": None, "unit": None,
        "sources": [], "supporting_evidence": [],
        "calculation": {"operation": None, "result": None},
        "insufficient_evidence": True, "error": None,
    }))
    assert "trillion" not in parsed["answer"] and "28,160" not in parsed["answer"], parsed


def test_parser_accepts_single_value_without_evidence():
    """parser: a single value without supporting_evidence is accepted"""
    parsed = parse_model_response(json.dumps({
        "answer": "x", "metric": "Net income", "value": "58,471", "year": 2024,
        "unit": "millions", "sources": [], "supporting_evidence": [],
        "calculation": {"operation": None, "result": None},
        "insufficient_evidence": False, "error": None,
    }))
    assert parsed["value"] == "58,471", parsed


# ==================================================
# CONSOLIDATED vs SEGMENT TABLES
# ==================================================

def test_segment_net_income_abstains():
    """segment: net income answered from a segment table abstains"""
    r = run(
        single_response(value="24,846",
                        sources=[{"document_id": DOC, "page": 79}],
                        supporting_evidence=[ni("24,846", 2024, page=79)]),
        [SEGMENT_NET_INCOME], Q_NET_INCOME,
    )
    assert abstained(r), r


def test_select_context_keeps_only_consolidated_tables():
    """select_context: segment tables are dropped"""
    ranked = [dict(SEGMENT_NET_INCOME, cross_encoder_score=6.9),
              dict(NET_INCOME, cross_encoder_score=6.5)]
    assert [c["page"] for c in select_context(ranked)] == [174]


# ==================================================
# RATIOS (percent_of): the direction comes from the question
# ==================================================

EXPENSE_FIRST = [ev("Total noninterest expense", "91,797"),
                 ev("Total net revenue", "177,556")]


def test_percent_of():
    """percent_of: expense is 51.70% of revenue"""
    r = run(calc_response("percent_of", "51.70", EXPENSE_FIRST),
            [EXPENSE, REVENUE], Q_RATIO)
    assert r.get("value") == "51.70%" and "51.70%" in r["answer"], r


def test_percent_of_wrong_model_arithmetic_corrected():
    """percent_of: wrong model arithmetic corrected"""
    r = run(calc_response("percent_of", "40.00", EXPENSE_FIRST),
            [EXPENSE, REVENUE], Q_RATIO)
    assert r.get("value") == "51.70%" and r.get("arithmetic_corrected") is True, r


def test_percent_of_inverse_model_result_corrected():
    """percent_of: the model's inverted result is corrected"""
    r = run(calc_response("percent_of", "193.42", EXPENSE_FIRST),
            [EXPENSE, REVENUE], Q_RATIO)
    assert r.get("value") == "51.70%" and r.get("arithmetic_corrected") is True, r


def test_percent_of_direction_taken_from_question():
    """percent_of: figures listed the wrong way round are fixed (the q34 case)"""
    r = run(
        calc_response("percent_of", "191.35",
                      [ev("Interest income", "193,933"),
                       ev("Interest expense", "101,350")]),
        [INTEREST_INCOME, INTEREST_EXPENSE], Q_INTEREST,
    )
    assert r.get("value") == "52.26%" and r.get("arithmetic_corrected") is True, r


def test_percent_of_unclear_direction_abstains():
    """percent_of: wording does not say which is the whole -> abstain"""
    r = run(calc_response("percent_of", "51.70", EXPENSE_FIRST),
            [EXPENSE, REVENUE], Q_UNCLEAR)
    assert abstained(r), r


def test_percent_of_same_metric_twice_abstains():
    """percent_of: the same metric twice abstains"""
    r = run(
        calc_response("percent_of", "100.00",
                      [ev("Total net revenue", "177,556"),
                       ev("Total net revenue", "177,556")]),
        [REVENUE], Q_RATIO,
    )
    assert abstained(r), r


def test_percent_change_on_two_metrics_abstains():
    """percent_change: two different metrics still abstains"""
    r = run(calc_response("percent_change", "51.70", EXPENSE_FIRST),
            [EXPENSE, REVENUE], Q_RATIO)
    assert abstained(r), r


# ==================================================
# EXACT ROW LOOKUP
# ==================================================

LABEL_INDEX = build_label_index([
    NET_INCOME, NET_INCOME_COMMON, EXPENSE, REVENUE,
    INTEREST_INCOME, INTEREST_EXPENSE, SEGMENT_NET_INCOME,
])


def test_labels_revenue_vs_expense():
    """labels: 'gap between revenue and expense' finds both rows"""
    found = find_question_labels(
        "What was the gap between total net revenue and total noninterest "
        "expense in 2024?", LABEL_INDEX)
    assert set(found) == {"total net revenue", "total noninterest expense"}, found


def test_labels_net_income_and_applicable():
    """labels: net income and net income applicable are both found"""
    found = find_question_labels(
        "What was the difference between net income and net income applicable "
        "to common stockholders in 2024?", LABEL_INDEX)
    assert set(found) == {
        label_key("net income"),
        label_key("net income applicable to common stockholders"),
    }, found


def test_labels_longer_label_wins():
    """labels: the longer label does not also count the shorter one"""
    found = find_question_labels(
        "What was net income applicable to common stockholders in 2024?", LABEL_INDEX)
    assert found == [label_key("net income applicable to common stockholders")], found


def test_labels_segment_rows_not_indexed():
    """labels: segment table rows are not in the index"""
    assert [c["page"] for c in LABEL_INDEX["net income"]] == [174]



def test_percent_wording_picks_percent():
    """percent: 'percentage' in the question gives a percent answer"""
    r = run(calc_response("percent_change", "18.00"), [NET_INCOME], Q_PERCENT)
    assert r.get("value") == "18.00%" and "increase" in r["answer"], r


def test_percent_wording_overrides_subtract():
    """percent: the model chose subtract but the question asks for a percentage"""
    r = run(calc_response("subtract", "8,919"), [NET_INCOME], Q_PERCENT)
    assert r.get("value") == "18.00%", r


def test_growth_without_percent_wording_gives_amount_and_percent():
    """q49: 'growth' alone -> amount as the headline, percent in the text"""
    r = run(calc_response("percent_change", "18.00"), [NET_INCOME], Q_GROWTH)
    assert r.get("value") == "8,919" and "18.00%" in r["answer"], r


def test_unnamed_row_abstains():
    """q40: a question that names no statement row abstains"""
    r = run(
        single_response(metric="Interest income", value="193,933",
                        supporting_evidence=[ev("Interest income", "193,933")]),
        [INTEREST_INCOME, NET_INTEREST_INCOME], Q_Q40,
    )
    assert abstained(r), r


def test_q40_rewrite_names_net_interest_income():
    """q40: after the rewrite the question names net interest income"""
    r = run(
        single_response(metric="Net interest income", value="92,583",
                        supporting_evidence=[ev("Net interest income", "92,583")]),
        [INTEREST_INCOME, NET_INTEREST_INCOME], rewrite_query(Q_Q40),
    )
    assert r.get("value") == "92,583", r


def test_vocabulary_rewrites():
    """rewrite: FY2024, top-line, attributable/shareholders, set aside"""
    assert (rewrite_query("What was the bank's top-line revenue for FY2024?")
            == "What was the bank's total net revenue for 2024?")
    assert "applicable to common stockholders" in rewrite_query(
        "What was net income attributable to common shareholders in 2024?")
    assert "provision for credit losses" in rewrite_query(
        "How much did JPMorgan set aside for credit losses in 2024?")


def test_plural_and_total_resolution():
    """labels: 'noninterest expenses' resolves to 'total noninterest expense'"""
    idx = build_label_index([REVENUE, EXPENSE, ODD_EXPENSE])
    found = find_question_labels(Q_RATIO_PLURAL, idx)
    assert set(found) == {"total net revenue", "total noninterest expense"}, found


def test_odd_expense_row_abstains():
    """q51: the bare 'Noninterest expense' row (51,357) is not the total -> abstain"""
    r = run(
        calc_response("percent_of", "28.92",
                      [ev("Noninterest expense", "51,357"),
                       ev("Total net revenue", "177,556")]),
        [ODD_EXPENSE, REVENUE, EXPENSE], Q_RATIO_PLURAL,
    )
    assert abstained(r), r


# ==================================================
# RUNNER
# ==================================================

def run_all():
    tests = [(name, fn) for name, fn in list(globals().items())
             if name.startswith("test_") and callable(fn)]
    failed = 0

    for name, fn in tests:
        label = (fn.__doc__ or name).strip().splitlines()[0]

        try:
            fn()
        except AssertionError as error:
            failed += 1
            print(f"[FAIL] {label}")
            if str(error):
                print(f"       {error}")
        except Exception as error:   # a crash in one test must not hide the rest
            failed += 1
            print(f"[ERR ] {label}\n       {type(error).__name__}: {error}")
        else:
            print(f"[OK ] {label}")

    print(f"\n{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    run_all()