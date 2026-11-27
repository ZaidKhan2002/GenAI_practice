import hashlib
import json

from collections import Counter

from datasets import load_dataset

from rag.ingestion import (
    process_documents,
    generate_embeddings,
    create_vector_index,
)
from rag.retrieval import create_bm25_index, build_label_index

TARGET_DOC = "jpmorgan_chase_2024"
DATASET_ID = "vidore/vidore_v3_finance_en"
DATASET_REVISION = "7f432c176d82e27546501ad8064a713ac3071809"
EXPECTED_SHA256 = "16a1d498004adecf53ad3313aa9bee980e4b67771dbfe0bb1872276896fc9780"   # filled in at Step 3
APPROVED_DOCUMENTS = frozenset({TARGET_DOC})

def _read_pages(target_doc):
    """Read approved pages at the pinned revision (not yet hash-verified)."""

    if target_doc not in APPROVED_DOCUMENTS:
        raise ValueError("Document is not approved")

    dataset = load_dataset(
        DATASET_ID, "corpus", split="test", revision=DATASET_REVISION
    )

    # Drop heavy columns (e.g. page images) so iterating is fast
    dataset = dataset.select_columns(
        ["doc_id", "page_number_in_doc", "markdown"]
    )

    pages = sorted(
        (row for row in dataset if row["doc_id"] == target_doc),
        key=lambda row: row["page_number_in_doc"]
    )

    return [
        {
            "document_id": page["doc_id"],
            "page": page["page_number_in_doc"],
            "text": page["markdown"],
        }
        for page in pages
    ]


def compute_content_hash(documents):
    """SHA-256 over each page's ID, number and text."""

    payload = json.dumps(
        [[d["document_id"], d["page"], d["text"]] for d in documents],
        ensure_ascii=False,
        separators=(",", ":"),
    )

    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def verify_documents(documents):
    """Fail closed: raise unless the content is exactly what was approved."""

    if not documents:
        raise RuntimeError("No approved pages were loaded")

    if any(d["document_id"] not in APPROVED_DOCUMENTS for d in documents):
        raise RuntimeError("Unapproved document in loaded pages")

    if compute_content_hash(documents) != EXPECTED_SHA256:
        raise RuntimeError("Document integrity check failed")


def load_documents(target_doc=TARGET_DOC):
    """Load and verify the pages of an approved document."""

    documents = _read_pages(target_doc)
    verify_documents(documents)

    return documents

_PIPELINE = None


def build_pipeline(force=False):
    """Load -> chunk -> embed -> FAISS + BM25. Built once per process."""

    global _PIPELINE

    if _PIPELINE is not None and not force:
        return _PIPELINE

    documents = load_documents()
    print(f"Loaded {len(documents)} pages")

    chunks = process_documents(documents)
    print("Chunk counts:", dict(Counter(c["chunk_type"] for c in chunks)))

    chunks = generate_embeddings(chunks)

    _PIPELINE = {
        "documents": documents,
        "chunks": chunks,
        "vector_index": create_vector_index(chunks),
        "bm25_index": create_bm25_index(chunks),
        "label_index": build_label_index(chunks),
    }

    return _PIPELINE


if __name__ == "__main__":
    # Diagnostic only: checks data loading and table chunking (no embeddings).
    docs = load_documents()
    print(f"Pages loaded: {len(docs)}")

    chunks = process_documents(docs)
    print("Chunk counts:", dict(Counter(c["chunk_type"] for c in chunks)))

    page_174 = [c for c in chunks if c["page"] == 174]
    print(f"Chunks on page 174: {len(page_174)}")

    tables = [c for c in page_174 if c["chunk_type"] == "table"]
    if tables:
        print("\nSample table chunk from page 174:\n")
        print(tables[0]["chunk_text"])
    else:
        print("\nNO table chunks on page 174 -> table chunking is failing.")
        raw = next((d["text"] for d in docs if d["page"] == 174), "")
        print("\nRaw markdown of page 174 (first 1500 chars):\n")
        print(raw[:1500])