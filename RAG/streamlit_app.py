"""Streamlit UI for the finance RAG API.

Run (two terminals, both from the RAG folder):
    1. uvicorn main:app
    2. streamlit run streamlit_app.py
"""
import os
import requests
import streamlit as st

API_URL = os.getenv("RAG_API_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT_SECONDS = 120   # a local 4B model can take a while on CPU
MAX_HISTORY = 10

EXAMPLE_QUESTIONS = [
    "What was JPMorgan's net income in 2024?",
    "What was JPMorgan's total net revenue in 2024?",
    "How much did net income increase or decrease from 2023 to 2024?",
    "What was the percentage change in net income from 2023 to 2024?",
    "What was JPMorgan's net income excluding taxes in 2024?",
]

st.set_page_config(page_title="Finance RAG", page_icon="📊", layout="centered")


# ==================================================
# API CLIENT
# ==================================================

def api_status():
    """Return "ready", "not_ready" or "down"."""

    try:
        response = requests.get(f"{API_URL}/ready", timeout=5)
    except requests.RequestException:
        return "down"

    return "ready" if response.ok else "not_ready"


def ask_api(question):
    """Send a question to /ask. Returns (result, error_message)."""

    try:
        response = requests.post(
            f"{API_URL}/ask",
            json={"question": question},
            headers={"X-API-Key": os.getenv("RAG_API_KEY", "")},
            timeout=TIMEOUT_SECONDS,
        )
    except requests.ConnectionError:
        return None, f"Cannot reach the API at {API_URL}. Is it running?"
    except requests.Timeout:
        return None, "The API took too long to answer. Try again."

    if response.status_code == 200:
        return response.json(), None

    if response.status_code == 401:
        return None, "API key rejected. Check that RAG_API_KEY matches the server's key."

    if response.status_code == 422:
        return None, "The question is invalid. Use 3 to 500 characters, without line breaks or tabs."

    if response.status_code == 429:
        return None, "Too many requests. Wait a minute and try again."

    # Other errors, e.g. 502 when the LLM layer fails
    try:
        detail = response.json().get("detail", response.text)
    except ValueError:
        detail = response.text

    return None, f"The API returned an error ({response.status_code}): {detail}"


# ==================================================
# RENDERING
# ==================================================

def render_result(result):
    """Show one answer: the answer itself, the key figure, and the evidence."""

    if result.get("insufficient_evidence"):
        st.warning(result["answer"])
    else:
        st.success(result["answer"])

        value = result.get("value")

        if value:
            unit = result.get("unit") or ""
            shown_unit = "" if value.endswith("%") else f" {unit}"
            label = result.get("metric") or "Result"
            year = f" ({result['year']})" if result.get("year") else ""
            st.metric(label + year, f"{value}{shown_unit}")

    # Show how the question was interpreted, if it was reworded
    if result.get("interpreted_question") != result.get("question"):
        st.caption(f"Interpreted as: {result['interpreted_question']}")

    if result.get("arithmetic_corrected"):
        st.caption("The model's own arithmetic was wrong, so it was recomputed.")

    sources = result.get("sources") or []
    evidence = result.get("supporting_evidence") or []

    if sources or evidence:
        with st.expander("Sources and evidence"):

            for source in sources:
                st.write(f"📄 {source['document_id']}, page {source['page']}")

            if evidence:
                st.dataframe(evidence, hide_index=True, use_container_width=True)


# ==================================================
# PAGE
# ==================================================

st.title("📊 Finance RAG")
st.caption("Ask questions about the JPMorgan Chase 2024 annual report.")

# Session state survives the script re-running on every click
if "history" not in st.session_state:
    st.session_state.history = []

# Sidebar: server status and example questions
with st.sidebar:

    status = api_status()

    if status == "ready":
        st.success("API ready")
    elif status == "not_ready":
        st.warning("API is up, but Ollama or the model isn't available")
    else:
        st.error("API not reachable")
        st.caption(f"It may still be starting. API address: {API_URL}")

    st.subheader("Try an example")
    clicked_example = None

    for example in EXAMPLE_QUESTIONS:
        if st.button(example, use_container_width=True):
            clicked_example = example

    if st.button("Clear history"):
        st.session_state.history = []

# Main input: a form sends the question once per click, not per keystroke
with st.form("ask_form"):
    typed_question = st.text_input(
        "Your question",
        placeholder="What was JPMorgan's net income in 2024?",
        max_chars=500,
    )
    submitted = st.form_submit_button("Ask")

question = clicked_example or (typed_question.strip() if submitted else None)

if question:
    with st.spinner("Searching the report..."):
        result, error = ask_api(question)

    if error:
        st.error(error)
    else:
        st.session_state.history.insert(0, result)
        del st.session_state.history[MAX_HISTORY:]

# Show answers, newest first (the latest one expanded)
for position, result in enumerate(st.session_state.history):
    with st.expander(f"Q: {result['question']}", expanded=(position == 0)):
        render_result(result)