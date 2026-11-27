"""Validation layer for the RAG pipeline.

The LLM is only trusted to *pick* figures. Every figure must be found,
exactly, in the retrieved context, and all arithmetic is done here in code.

Flow (see answer_rag_query):
    year check -> LLM generation -> evidence check
        -> calculation path (add / subtract / percent_change)
        -> or single-value path (value, sources, metric/year/unit)
"""

import re
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

from rag.generation import create_rag_prompt, generate_answer

import logging

logger = logging.getLogger("rag.validation")


# ==================================================
# CONFIGURATION
# ==================================================

# Skip the LLM when even the best chunk is irrelevant to the question
# (cross-encoder score from reranking). None = disabled. Calibrate from the
# "context:" debug lines before enabling, e.g. -5.0.
MIN_RELEVANCE_SCORE = 2.0

# Figures must come from structured table chunks (exact row label / year /
# value, one consistent unit). Narrative text can't be checked that precisely
# (a segment's "net income" looks the same as the consolidated one), so it is
# excluded. Set to False to accept narrative evidence again.
REQUIRE_TABLE_EVIDENCE = True

# Canonical unit -> phrases that may appear in the chunk text.
UNIT_ALIASES = {
    "millions": ["in millions", "million"],
    "billions": ["in billions", "billion"],
    "thousands": ["in thousands", "thousand"],
    "units": ["units", "unit"],
    "percentage": ["%", "percent", "percentage"],
}

# Only tables from the primary consolidated statements count as evidence.
# The report repeats labels such as "Net income" or "Total net revenue" in
# business-segment tables ("Selected income statement") with smaller figures.
# Each is a real row/year/value, so without this rule a segment figure can be
# returned for a firm-wide question. The statement title is the "Statement:"
# line written by ingestion.create_table_chunks.
REQUIRE_PRIMARY_STATEMENT = True
PRIMARY_STATEMENT_PREFIXES = ("consolidated",)

_SUBTRACT_OPERATIONS = ("subtract", "subtraction")
_ADD_OPERATIONS = ("add", "addition")

_YEAR_PATTERN = re.compile(r"\b(?:19|20)\d{2}\b")
_METRIC_LINE = re.compile(r"^Metric:\s*(.+)$", re.MULTILINE)
_YEAR_VALUE_LINE = re.compile(r"^(\d{4}):\s*(.+)$", re.MULTILINE)
_NUMBER_IN_TEXT = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?(?![\w.])")
_NUMBER_NOISE = re.compile(
    r"usd|us\$|\$|millions?|billions?|thousands?|%|[,\s()]"
)
_STATEMENT_LINE = re.compile(r"^Statement:\s*(.+)$", re.MULTILINE)


# ==================================================
# STEP 1: REQUESTED-YEAR CHECK
# ==================================================

def has_year_evidence(query, retrieved_chunks):
    """True if every year named in the question appears in the context."""

    requested_years = set(_YEAR_PATTERN.findall(query))

    # No year requested: let the pipeline continue
    if not requested_years:
        return True

    texts = [chunk.get("chunk_text", "") for chunk in retrieved_chunks]

    return all(
        any(re.search(rf"\b{year}\b", text) for text in texts)
        for year in requested_years
    )


# ==================================================
# STEP 2: NUMBER PARSING
# ==================================================

def normalize_numeric_value(value):
    """Parse "$ 75,081", "(1,234)" or "18.00%" into a Decimal (or None).

    Caveat: scale words are stripped, so "17.6 billion" becomes 17.6.
    The unit is checked separately; do not compare scaled values directly.
    """

    if value is None:
        return None

    text = str(value).strip().lower()
    negative = text.startswith("(") and text.endswith(")")

    text = _NUMBER_NOISE.sub("", text)

    if negative:
        text = "-" + text

    try:
        number = Decimal(text)
    except (InvalidOperation, ValueError):
        return None

    # Reject "nan" / "infinity" which Decimal happily parses
    return number if number.is_finite() else None


def extract_numeric_values(text):
    """All numbers in a piece of text, as Decimals."""

    values = []

    for number in _NUMBER_IN_TEXT.findall(text):
        try:
            values.append(Decimal(number.replace(",", "")))
        except InvalidOperation:
            continue

    return values


def normalize_unit(unit):
    """Map free-text units ("USD millions", "$ in millions") to a canonical key."""

    u = unit.lower().strip()

    if "million" in u:
        return "millions"
    if "billion" in u:
        return "billions"
    if "thousand" in u:
        return "thousands"
    if "%" in u or "percent" in u:
        return "percentage"

    return u


# ==================================================
# STEP 3: EVIDENCE MATCHING
# ==================================================

def _norm_label(label):
    """Case/punctuation-insensitive form of a metric label."""

    return re.sub(r"[^a-z0-9]+", " ", str(label).lower()).strip()


def _table_row_facts(chunk):
    """Parse a table chunk into (row label, {year: value}), or None.

    Table chunks (see ingestion.create_table_chunks) look like:
        Metric: Net income
        2024: 58,471
        2023: 49,552
    """

    if chunk.get("chunk_type") != "table":
        return None

    text = chunk.get("chunk_text", "")
    metric_match = _METRIC_LINE.search(text)

    if not metric_match:
        return None

    by_year = {
        int(year): normalize_numeric_value(raw)
        for year, raw in _YEAR_VALUE_LINE.findall(text)
    }

    return metric_match.group(1).strip(), by_year

def statement_title(chunk):
    """The statement/table title of a table chunk ("" if there is none)."""

    match = _STATEMENT_LINE.search(chunk.get("chunk_text", ""))

    return match.group(1).strip() if match else ""


def is_primary_statement(chunk):
    """True for table chunks from a primary consolidated statement."""

    return statement_title(chunk).lower().startswith(PRIMARY_STATEMENT_PREFIXES)

normalize_label = _norm_label   # public name, used by retrieval.py


def _singular(word):
    """expenses -> expense. Applied to both sides of every label comparison."""

    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]

    return word


def label_key(text):
    """Comparison form of a row label or question: lowercase, no punctuation, singular."""

    return " ".join(_singular(word) for word in _norm_label(text).split())


def primary_row_label(chunk):
    """Comparison key of a primary-statement table row's label, else None."""

    facts = _table_row_facts(chunk)

    if facts is None:
        return None

    if REQUIRE_PRIMARY_STATEMENT and not is_primary_statement(chunk):
        return None

    return label_key(facts[0])

def chunk_supports(chunk, metric, year, number):
    """True if the chunk really contains this exact metric / year / value."""

    if not metric or number is None:
        return False

    facts = _table_row_facts(chunk)

    if facts is not None:

        # Segment tables repeat consolidated labels with different figures
        if REQUIRE_PRIMARY_STATEMENT and not is_primary_statement(chunk):
            return False

        row_label, by_year = facts

        # The model must use the row's own label, not a paraphrase
        if _norm_label(row_label) != _norm_label(metric):
            return False

        if year is None:
            return number in by_year.values()

        try:
            year = int(year)
        except (TypeError, ValueError):
            return False

        # Value must belong to THAT year, not just appear somewhere in the row
        return by_year.get(year) == number

    if REQUIRE_TABLE_EVIDENCE:
        return False

    # Narrative chunk: no structure, so only a loose check is possible
    text = chunk.get("chunk_text", "")

    if metric.lower() not in text.lower():
        return False

    if year is not None and not re.search(rf"\b{re.escape(str(year))}\b", text):
        return False

    return number in extract_numeric_values(text)


def _supporting_chunks(metric, value, year, retrieved_chunks):
    """Chunks that contain this exact metric / year / value."""

    number = normalize_numeric_value(value)

    if not metric or number is None:
        return []

    return [
        chunk for chunk in retrieved_chunks
        if chunk_supports(chunk, metric, year, number)
    ]


def explain_unverified_evidence(evidence_items, retrieved_chunks):
    """Describe which evidence figures failed and which table rows were retrieved.

    Used only to build a helpful abstention message.
    """

    row_labels = sorted({
        facts[0]
        for facts in (_table_row_facts(c) for c in retrieved_chunks)
        if facts
    })

    problems = []

    for item in evidence_items:

        if not isinstance(item, dict):
            problems.append("evidence item is not an object")
            continue

        metric = item.get("metric")
        value = item.get("value")
        year = item.get("year")

        if normalize_numeric_value(value) is None:
            problems.append(f"{metric!r} = {value!r}: not a readable number")
            continue

        if _supporting_chunks(metric, value, year, retrieved_chunks):
            continue

        problems.append(
            f"{metric!r} = {value!r} ({year}) is not an exact row/year/value "
            f"in the retrieved chunks; rows retrieved: {row_labels}"
        )

    return problems


# ==================================================
# STEP 4: ANSWER VALIDATORS
# ==================================================

def validate_generated_value(response, retrieved_chunks):
    """The top-level metric/value/year is backed by a retrieved chunk."""

    metric = response.get("metric")
    value = response.get("value")
    year = response.get("year")

    if not metric or value is None or year is None:
        return False

    return bool(_supporting_chunks(metric, value, year, retrieved_chunks))

def validate_metric_year_unit(response, retrieved_chunks):
    """Value is verified, and the unit appears in a chunk for that metric/year."""

    if not validate_generated_value(response, retrieved_chunks):
        return False

    metric = response.get("metric")
    year = response.get("year")
    unit = response.get("unit")

    if not metric or year is None or not unit:
        return False

    unit_key = normalize_unit(unit)
    expected_units = UNIT_ALIASES.get(unit_key, [unit_key])
    year_pattern = re.compile(rf"\b{re.escape(str(year))}\b")

    for chunk in retrieved_chunks:

        text = chunk.get("chunk_text", "").lower()

        if (
            metric.lower() in text
            and year_pattern.search(text)
            and any(alias in text for alias in expected_units)
        ):
            return True

    return False


def validate_multiple_evidence(evidence_items, retrieved_chunks):
    """Every supporting_evidence figure is backed by a retrieved chunk."""

    if not evidence_items:
        return False

    for evidence in evidence_items:

        if not isinstance(evidence, dict):
            return False

        metric = evidence.get("metric")
        value = evidence.get("value")

        if not metric or value is None:
            return False

        if not _supporting_chunks(
            metric, value, evidence.get("year"), retrieved_chunks
        ):
            return False

    return True


# ==================================================
# STEP 5: ABSTENTION RESPONSE
# ==================================================

def create_abstention_response(reason):
    """A well-formed 'insufficient evidence' response carrying the reason."""

    return {
        "answer": reason,
        "metric": None,
        "value": None,
        "year": None,
        "unit": None,
        "sources": [],
        "supporting_evidence": [],
        "calculation": {"operation": None, "result": None},
        "insufficient_evidence": True,
        "error": None
    }

def abstain_safely(message, detail):
    """Fixed message for the user; detail only in debug logs."""
    logger.debug("abstention detail: %s", detail)
    return create_abstention_response(message)

# ==================================================
# STEP 6: CALCULATIONS (done in code, never by the LLM)
# ==================================================

def _has_two_distinct_years(years):
    return bool(years) and len(years) == 2 and None not in years and years[0] != years[1]


def _order_by_year(values, years):
    """[(later_year, later_value), (earlier_year, earlier_value)]."""

    return sorted(zip(years, values), reverse=True)


def compute_calculation(evidence_values, operation, years=None):
    """Add or subtract two verified figures.

    Subtraction across two different years is later minus earlier, so the sign
    shows an increase (+) or decrease (-). Same-year differences are magnitudes.
    """

    if len(evidence_values) != 2:
        return None

    first, second = evidence_values

    if operation in _SUBTRACT_OPERATIONS:

        if _has_two_distinct_years(years):
            (_, later), (_, earlier) = _order_by_year(evidence_values, years)
            return later - earlier

        return abs(first - second)

    if operation in _ADD_OPERATIONS:
        return first + second

    return None


def compute_percent_change(evidence_values, years):
    """(later - earlier) / |earlier| * 100, rounded to 2 decimals."""

    if len(evidence_values) != 2 or not _has_two_distinct_years(years):
        return None

    (_, later), (_, earlier) = _order_by_year(evidence_values, years)

    if earlier == 0:
        return None

    change = (Decimal(later) - Decimal(earlier)) / Decimal(abs(earlier)) * 100

    return change.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

def compute_percent_of(values):
    """part / whole * 100, rounded to 2 decimals (first figure = the part)."""

    if len(values) != 2:
        return None

    part, whole = values

    if whole == 0:
        return None

    return (Decimal(part) / Decimal(whole) * 100).quantize(
        Decimal("0.01"), rounding=ROUND_HALF_UP
    )


def _extract_integer_figures(supporting_evidence):
    """Return (values, years, error). Only whole-number figures are supported."""

    values, years = [], []

    for item in supporting_evidence:

        number = normalize_numeric_value(item.get("value"))

        if number is None:
            return None, None, "The supporting calculation values are invalid."

        if number != number.to_integral_value():
            return None, None, (
                "The calculation contains unsupported decimal values: "
                f"{item.get('metric')!r} = {item.get('value')!r} "
                f"({item.get('year')}, page {item.get('page')})"
            )

        values.append(int(number))
        years.append(item.get("year"))

    return values, years, None

_SCALE_WORDS = {"millions": "million", "billions": "billion", "thousands": "thousand"}

def _format_amount(number, unit):
    """Display form of a verified figure: 58471, "$ millions" -> "$58,471 million"."""

    unit = unit or ""
    key = normalize_unit(unit)

    if key == "percentage":
        return f"{number:,}%"

    prefix = "$" if ("$" in unit or "usd" in unit.lower()) else ""
    scale = _SCALE_WORDS.get(key)

    if scale:
        suffix = f" {scale}"
    elif unit.strip() and not prefix:
        suffix = f" {unit.strip()}"
    else:
        suffix = ""

    return f"{prefix}{number:,}{suffix}"


def _finalize_percent_change(response, values, years):
    """Verify and rewrite a percent_change response using code-side math."""

    supporting_evidence = response["supporting_evidence"]

    # Percent change only makes sense for ONE metric across two years
    if len({_norm_label(item["metric"]) for item in supporting_evidence}) != 1:
        return create_abstention_response(
            "A percentage change needs the same metric for both years."
        )

    pct = compute_percent_change(values, years)

    if pct is None:
        return create_abstention_response(
            "A percentage change needs two different years "
            "and a non-zero earlier value."
        )

    (later_year, later_value), (earlier_year, earlier_value) = _order_by_year(
        values, years
    )

    model_result = normalize_numeric_value(response["calculation"].get("result"))
    model_matches = (
        model_result is not None and abs(model_result - pct) <= Decimal("0.01")
    )

    direction = "increase" if pct >= 0 else "decrease"

    response["answer"] = (
        f"{abs(pct)}% {direction} from {earlier_year} to {later_year} "
        f"(computed from {earlier_value:,} and {later_value:,})"
    )
    response["metric"] = response.get("metric") or supporting_evidence[0]["metric"]
    response["value"] = f"{abs(pct)}%"
    response["unit"] = "percent"
    response["year"] = later_year
    response["calculation"]["result"] = str(pct)
    response["arithmetic_corrected"] = not model_matches

    return response

# "percentage of X ..." / "ratio of A to B": X (resp. B) is the WHOLE (denominator)
_PERCENT_OF_PHRASE = re.compile(
    r"\b(?:percentage|percent|share|proportion|portion)\s+of\s+(.+?)"
    r"(?=\s+(?:in|was|is|were|are|has|had|consumed|used|paid|taken|spent|"
    r"accounted|represented)\b|[?.,;]|$)",
    re.IGNORECASE,
)
_RATIO_OF_PHRASE = re.compile(
    r"\bratio of\s+.+?\s+to\s+(.+?)(?=\s+in\b|[?.,;]|$)", re.IGNORECASE
)


def _label_tokens(text):
    return set(re.findall(r"[a-z0-9]+", re.sub(r"['’\-]", "", str(text).lower())))


def _ratio_roles(query, metrics):
    """(part_index, whole_index) read from the question's wording, or None.

    "What percentage of interest income was paid out as interest expense?"
    -> the whole is interest income, the part is interest expense.
    """

    match = _PERCENT_OF_PHRASE.search(query) or _RATIO_OF_PHRASE.search(query)

    if not match:
        return None

    whole_tokens = _label_tokens(match.group(1))
    scores = []

    for metric in metrics:
        tokens = _label_tokens(metric)
        union = whole_tokens | tokens
        scores.append(len(whole_tokens & tokens) / len(union) if union else 0.0)

    whole_index = scores.index(max(scores))
    part_index = 1 - whole_index

    # Require a clear winner, otherwise the direction is not verifiable
    if scores[whole_index] < 0.5 or scores[whole_index] - scores[part_index] < 0.2:
        return None

    return part_index, whole_index

def _finalize_percent_of(response, values, years, query):
    """Verify and rewrite a percent_of response. Direction comes from the question."""

    evidence = response["supporting_evidence"]

    # A ratio compares two DIFFERENT metrics from the SAME year
    if len({_norm_label(item["metric"]) for item in evidence}) != 2:
        return create_abstention_response(
            "A 'percentage of' calculation needs two different metrics."
        )

    if None in years or len(set(years)) != 1:
        return create_abstention_response(
            "A 'percentage of' calculation needs both figures from the same year."
        )

    roles = _ratio_roles(query, [item["metric"] for item in evidence])

    if roles is None:
        return create_abstention_response(
            "Which figure is the part and which is the whole could not be "
            "determined from the question."
        )

    part_index, whole_index = roles
    part, whole = values[part_index], values[whole_index]
    part_item, whole_item = evidence[part_index], evidence[whole_index]

    pct = compute_percent_of([part, whole])

    if pct is None:
        return create_abstention_response(
            "The 'percentage of' calculation has a zero or missing denominator."
        )

    model_result = normalize_numeric_value(response["calculation"].get("result"))
    model_matches = (
        model_result is not None and abs(model_result - pct) <= Decimal("0.01")
    )

    year = years[0]

    response["answer"] = (
        f"{part_item['metric']} is {pct}% of {whole_item['metric']} in {year} "
        f"({part:,} ÷ {whole:,})"
    )
    response["metric"] = f"{part_item['metric']} as % of {whole_item['metric']}"
    response["value"] = f"{pct}%"
    response["unit"] = "percent"
    response["year"] = year
    response["calculation"]["result"] = str(pct)
    response["arithmetic_corrected"] = not model_matches

    return response


def _finalize_add_subtract(response, values, years):
    """Verify and rewrite an add/subtract response using code-side math."""

    operation = response["calculation"]["operation"]
    recomputed = compute_calculation(values, operation, years)

    if recomputed is None:
        return create_abstention_response(
            "The calculation needs exactly two supported figures "
            f"(got {len(values)}) and a supported operation."
        )

    model_result = normalize_numeric_value(response["calculation"].get("result"))
    model_matches = (
        model_result is not None
        and model_result == model_result.to_integral_value()
        and abs(int(model_result)) == abs(recomputed)
    )

    amount = abs(recomputed)
    figures = " and ".join(f"{v:,}" for v in values)
    amount_text = _format_amount(amount, response.get("unit"))

    # Direction wording only makes sense for a two-year subtraction
    direction = ""
    if operation in _SUBTRACT_OPERATIONS and _has_two_distinct_years(years):
        direction = " increase" if recomputed >= 0 else " decrease"

    response["answer"] = f"{amount_text}{direction} (computed from {figures})".replace("  ", " ")
    response["value"] = f"{amount:,}"
    response["calculation"]["result"] = f"{recomputed:,}"
    response["arithmetic_corrected"] = not model_matches

    return response


# ==================================================
# STEP 7: MAIN PIPELINE
# ==================================================

_PERCENT_WORDING = re.compile(r"%|\bpercent(?:age)?\b", re.IGNORECASE)


def _finalize_change_with_percent(response, values, years):
    """A change over time asked without percent wording ("growth in X"):
    the amount is the headline, the percent is added to the text."""

    metrics = {label_key(item["metric"]) for item in response["supporting_evidence"]}

    if len(metrics) != 1 or not _has_two_distinct_years(years):
        return create_abstention_response(
            "A change over time needs the same metric for two different years."
        )

    response["calculation"]["operation"] = "subtract"
    result = _finalize_add_subtract(response, values, years)

    pct = compute_percent_change(values, years)

    if not result.get("insufficient_evidence") and pct is not None:
        result["answer"] += f"; relative change {pct:+}%"

    return result


def _answer_calculation(response, query, retrieved_chunks):
    """Calculation path: verified figures in, code-computed result out."""

    # Every metric used must be one the question names
    named = _question_labels(retrieved_chunks)

    if not named:
        return create_abstention_response(
            "The question does not name statement rows that the calculation "
            "can be verified against."
        )

    used = {label_key(item["metric"]) for item in response["supporting_evidence"]}

    if not used <= named:
        return abstain_safely(
            "The calculation uses a metric the question does not name.",
            (named, used)
        )

    values, years, error = _extract_integer_figures(response["supporting_evidence"])

    if error:
        return abstain_safely("The calculation figures are not supported.", error)

    operation = response["calculation"]["operation"]
    wants_percent = bool(_PERCENT_WORDING.search(query))
    one_metric_two_years = len(used) == 1 and _has_two_distinct_years(years)

    # The question's wording decides percent vs amount, not the model's pick
    if operation == "subtract" and wants_percent and one_metric_two_years:
        operation = response["calculation"]["operation"] = "percent_change"

    if operation == "percent_change" and not wants_percent:
        return _finalize_change_with_percent(response, values, years)

    if operation == "percent_change":
        return _finalize_percent_change(response, values, years)

    if operation == "percent_of":
        return _finalize_percent_of(response, values, years, query)

    return _finalize_add_subtract(response, values, years)

def _best_supporting_chunk(response, retrieved_chunks):
    """The verified chunk to cite: the model's own page if valid, else the first."""

    supporting = _supporting_chunks(
        response["metric"], response["value"], response["year"], retrieved_chunks
    )

    cited = {
        (s.get("document_id"), s.get("page"))
        for s in response.get("sources", []) if isinstance(s, dict)
    }

    return next(
        (c for c in supporting if (c["document_id"], c["page"]) in cited),
        supporting[0],
    )

def _question_labels(retrieved_chunks):
    """Row labels the question names, read from the chunks that retrieval
    flagged as exact-label matches (see retrieval.retrieve_context)."""

    return {
        label
        for label in (
            primary_row_label(c) for c in retrieved_chunks if c.get("exact_label")
        )
        if label
    }

def _answer_single_value(response, retrieved_chunks):
    """Single-value path: verify the value, then rebuild everything around it."""

    if not validate_generated_value(response, retrieved_chunks):
        return create_abstention_response(
            "The generated financial value could not be verified "
            "against the retrieved document evidence."
        )

    if not validate_metric_year_unit(response, retrieved_chunks):
        return abstain_safely(
            "The generated metric, year or unit could not be verified.",
            (response.get("metric"), response.get("year"), response.get("unit"))
        )

    # The answer must be for a row the question names (see
    # retrieval.exact_label_chunks). A question that names no row can't be
    # checked, so it abstains instead of trusting the model's choice of row.
    named = _question_labels(retrieved_chunks)

    if not named:
        return create_abstention_response(
            "The question does not name a statement row that the answer "
            "can be verified against."
        )

    if label_key(response["metric"]) not in named:
        return abstain_safely(
            "The answer is for a different metric than the one asked about.",
            (named, response["metric"])
        )

    # Everything below is built from the verified row, not from the model
    number = normalize_numeric_value(response["value"])
    chunk = _best_supporting_chunk(response, retrieved_chunks)
    row_label = _table_row_facts(chunk)[0]

    response["metric"] = row_label
    response["value"] = f"{number:,}"
    response["supporting_evidence"] = [{
        "metric": row_label,
        "value": f"{number:,}",
        "year": response["year"],
        "document_id": chunk["document_id"],
        "page": chunk["page"],
    }]
    response["sources"] = _sources_from_evidence(response["supporting_evidence"])
    response["answer"] = (
        f"{row_label} in {response['year']}: "
        f"{_format_amount(number, response['unit'])}"
    )

    return response

def _requested_years(query):
    """Years named in the question, e.g. {2023, 2024}."""
    return {int(year) for year in _YEAR_PATTERN.findall(query)}


def validate_year_alignment(query, response):
    """The answer must be for the year(s) the question asked about."""

    requested = _requested_years(query)

    if not requested:
        return True

    if response["calculation"].get("operation") is not None:
        used = {item["year"] for item in response["supporting_evidence"]}
        aligned = used == requested
    else:
        used = {response.get("year")}
        aligned = response.get("year") in requested

    if not aligned:
        logger.warning(
            "year mismatch: question asks %s, answer uses %s",
            sorted(requested), sorted(y for y in used if y is not None),
        )

    return aligned


def validate_evidence_citations(response, retrieved_chunks):
    """Each evidence item must cite a page that really contains its figure."""

    for item in response.get("supporting_evidence", []):

        supporting = _supporting_chunks(
            item.get("metric"), item.get("value"), item.get("year"),
            retrieved_chunks
        )

        if not any(
            chunk["document_id"] == item["document_id"]
            and chunk["page"] == item["page"]
            for chunk in supporting
        ):
            return False

    return True


def validate_answer_matches_evidence(response):
    """If the model supplied evidence, it must be about the answer's metric.

    Only the metric is compared. Year, value and page in the model's evidence
    are not used: they are rebuilt from the verified row.
    """

    evidence = response.get("supporting_evidence") or []

    if not evidence:
        return True

    answered = _norm_label(response.get("metric"))

    if any(_norm_label(item["metric"]) == answered for item in evidence):
        return True

    logger.warning(
        "answer/evidence metric mismatch: answer=%r evidence=%s",
        response.get("metric"), [item["metric"] for item in evidence],
    )

    return False

def _sources_from_evidence(supporting_evidence):
    """Citations built from the verified evidence, not from the model's list."""

    seen, sources = set(), []

    for item in supporting_evidence:
        key = (item["document_id"], item["page"])
        if key not in seen:
            seen.add(key)
            sources.append({"document_id": key[0], "page": key[1]})

    return sources

def has_conflicting_values(item, retrieved_chunks):
    """True if primary-statement rows disagree on this metric and year."""

    key = label_key(item["metric"])
    values = set()

    for chunk in retrieved_chunks:
        if primary_row_label(chunk) != key:
            continue

        value = _table_row_facts(chunk)[1].get(int(item["year"]))

        if value is not None:
            values.add(value)

    return len(values) > 1

def answer_rag_query(query, retrieved_chunks):
    """Generate an answer for `query` and verify it against the evidence.

    Returns either a verified answer or an abstention. Responses from the LLM
    layer that failed outright carry a non-null "error".
    """

    if not retrieved_chunks:
        return create_abstention_response("No relevant information was retrieved.")

    if MIN_RELEVANCE_SCORE is not None:
        scores = [
            c["cross_encoder_score"]
            for c in retrieved_chunks if "cross_encoder_score" in c
        ]
        if scores and max(scores) < MIN_RELEVANCE_SCORE:
            return create_abstention_response(
                "This question does not appear to be about the financial "
                "statements in the report."
            )

    if not has_year_evidence(query, retrieved_chunks):
        return create_abstention_response(
            "The retrieved document context does not contain "
            "financial information for the requested year."
        )

    response = generate_answer(create_rag_prompt(query, retrieved_chunks))

    # Generation failed, or the model itself reported insufficient evidence
    if response.get("error") is not None:
        return response

    if response.get("insufficient_evidence"):
        return response

    calculation = response.get("calculation", {})

    if not isinstance(calculation, dict):
        return create_abstention_response(
            "The generated calculation format is invalid."
        )

    is_calculation = calculation.get("operation") is not None
    supporting_evidence = response.get("supporting_evidence", [])

    if is_calculation:

        # Every figure the model cites must exist, on the page it cites
        if not validate_multiple_evidence(supporting_evidence, retrieved_chunks):
            problems = explain_unverified_evidence(
                supporting_evidence, retrieved_chunks
            )
            return abstain_safely(
                "One or more supporting figures could not be verified.",
                problems
            )

        if not validate_evidence_citations(response, retrieved_chunks):
            return create_abstention_response(
                "A supporting figure is cited to a page that does not contain it."
            )

    if not validate_year_alignment(query, response):
        return create_abstention_response(
            "The answer is for a different year than the one asked about."
        )

    if is_calculation:
            result = _answer_calculation(response, query, retrieved_chunks)
    else:
        result = _answer_single_value(response, retrieved_chunks)

    if result.get("error") is None and not result.get("insufficient_evidence"):
        if not result.get("supporting_evidence"):
            logger.warning("rejected: successful answer without evidence")
            return create_abstention_response(
                "The answer could not be verified against document evidence."
            )
        if any(has_conflicting_values(item, retrieved_chunks)
               for item in result["supporting_evidence"]):
                logger.warning("rejected: conflicting values in retrieved tables")
                return create_abstention_response(
                "The retrieved statements show conflicting values for this figure."
            )
        result["sources"] = _sources_from_evidence(result["supporting_evidence"])

    return result