#!/usr/bin/env python3
"""
Build a FAISS cosine-similarity index for ASK STARK.

Input:
    knowledge_documents.jsonl

Outputs:
    stark_faiss.index
    stark_faiss_metadata.json

Install:
    pip install sentence-transformers faiss-cpu numpy

Run:
    python build_faiss_index.py
"""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "knowledge_documents.jsonl"
INDEX_FILE = BASE_DIR / "stark_faiss.index"
METADATA_FILE = BASE_DIR / "stark_faiss_metadata.json"

# Lightweight baseline model. We can compare it with stronger models later.
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 32


def load_documents(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find {path.name}. Put it in the same folder as this script."
        )

    documents = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {exc}"
                ) from exc

            if not item.get("doc_id") or not item.get("text"):
                print(f"Skipping line {line_number}: missing doc_id or text.")
                continue

            documents.append(item)

    if not documents:
        raise ValueError("No valid documents found in knowledge_documents.jsonl.")

    return documents


def main() -> None:
    print("ASK STARK — FAISS index builder")
    print("=" * 42)

    documents = load_documents(INPUT_FILE)
    texts = [doc["text"] for doc in documents]

    print(f"Loaded {len(documents)} knowledge documents.")
    print(f"Loading embedding model: {MODEL_NAME}")

    model = SentenceTransformer(MODEL_NAME)

    print("Generating embeddings. The first run may download the model...")
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    embeddings = np.asarray(embeddings, dtype="float32")

    if embeddings.ndim != 2 or embeddings.shape[0] != len(documents):
        raise RuntimeError("Embedding output shape does not match document count.")

    # Normalized vectors + inner product = cosine similarity.
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    faiss.write_index(index, str(INDEX_FILE))

    metadata = {
        "project": "ASK STARK",
        "embedding_model": MODEL_NAME,
        "similarity_metric": "cosine_similarity_via_normalized_inner_product",
        "embedding_dimension": int(dimension),
        "document_count": len(documents),
        "documents": [
            {
                "doc_id": doc["doc_id"],
                "doc_type": doc.get("doc_type"),
                "title": doc.get("title"),
                "text": doc["text"],
                "metadata": doc.get("metadata", {}),
            }
            for doc in documents
        ],
    }

    with METADATA_FILE.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)

    # Read the saved index back to verify that it can be loaded.
    saved_index = faiss.read_index(str(INDEX_FILE))
    if saved_index.ntotal != len(documents):
        raise RuntimeError("Saved FAISS index count does not match input documents.")

    print("\nIndex built successfully.")
    print(f"Documents indexed : {saved_index.ntotal}")
    print(f"Vector dimension  : {dimension}")
    print(f"FAISS index       : {INDEX_FILE.name}")
    print(f"Metadata          : {METADATA_FILE.name}")
    print("\nNext: build a retrieval script to search this index with questions.")


if __name__ == "__main__":
    main()
