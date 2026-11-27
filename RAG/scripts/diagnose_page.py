"""Show the table structure of pages containing a given row label.

Usage: python diagnose_page.py "Total assets"
"""

import sys

from rag.explore_dataset import load_documents

needle = sys.argv[1].lower()

for page in load_documents():
    table_lines = [
        line for line in page["text"].splitlines() if line.strip().startswith("|")
    ]

    if any(needle in line.lower() for line in table_lines):
        print(f"\n=== page {page['page']} ({len(table_lines)} table lines) ===")
        print("\n".join(table_lines[:6]))
        print("...")
        print("\n".join(line for line in table_lines if needle in line.lower()))