"""Show every table row with a given label: page, statement title, values.

Usage: python diagnose_labels.py "Total net revenue" "Net income"
"""

import re
import sys

from rag.explore_dataset import load_documents
from rag.ingestion import process_documents


def field(text, name):
    match = re.search(rf"^{name}:\s*(.+)$", text, re.MULTILINE)
    return match.group(1).strip() if match else ""


def norm(label):
    return re.sub(r"[^a-z0-9]+", " ", label.lower()).strip()


chunks = [c for c in process_documents(load_documents()) if c["chunk_type"] == "table"]

labels = sys.argv[1:] or [
    "Total net revenue",
    "Net income",
    "Total noninterest expense",
    "Income before income tax expense",
]

for label in labels:
    rows = [c for c in chunks if norm(field(c["chunk_text"], "Metric")) == norm(label)]
    print(f"\n=== {label}: {len(rows)} table rows ===")

    for c in rows:
        text = c["chunk_text"]
        values = ", ".join(
            f"{y}: {v}"
            for y, v in re.findall(r"^(\d{4}):\s*(.+)$", text, re.MULTILINE)
        )
        print(f"p{c['page']:<4} {c['chunk_id']:<34} [{field(text, 'Statement')[:55]}]  {values}")