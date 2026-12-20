#!/usr/bin/env python3
"""
ASK STARK: Search the existing FAISS knowledge index with natural-language questions.

Required files in the same folder:
    stark_faiss.index
    stark_faiss_metadata.json

Install (if not already installed):
    pip install sentence-transformers faiss-cpu numpy

Examples:
    python retrieve_ask_stark.py
    python retrieve_ask_stark.py --question "Which Peter Parker has organic web production?"
    python retrieve_ask_stark.py --question "What are Iron Man's limitations?" --top-k 5
    python retrieve_ask_stark.py --question "Tell me about Peter Parker" --doc-type characters
    python retrieve_ask_stark.py --question "What happened in this film?" --continuity mcu
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).resolve().parent
INDEX_FILE = BASE_DIR / "stark_faiss.index"
METADATA_FILE = BASE_DIR / "stark_faiss_metadata.json"

# Must match the model used by build_faiss_index.py.
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_index_and_metadata() -> tuple[Any, dict[str, Any]]:
    """Load the saved FAISS index and its aligned document metadata."""
    if not INDEX_FILE.exists():
        raise FileNotFoundError(
            f"Missing {INDEX_FILE.name}. Run build_faiss_index.py first."
        )
    if not METADATA_FILE.exists():
        raise FileNotFoundError(
            f"Missing {METADATA_FILE.name}. Run build_faiss_index.py first."
        )

    index = faiss.read_index(str(INDEX_FILE))
    with METADATA_FILE.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    documents = metadata.get("documents")
    if not isinstance(documents, list):
        raise ValueError(
            "Metadata file must contain a 'documents' list."
        )

    if index.ntotal != len(documents):
        raise ValueError(
            "FAISS/metadata mismatch: "
            f"index has {index.ntotal} vectors, metadata has {len(documents)} docs. "
            "Re-run build_faiss_index.py."
        )

    expected_dimension = metadata.get("embedding_dimension")
    if expected_dimension is not None and index.d != expected_dimension:
        raise ValueError(
            f"Dimension mismatch: index={index.d}, "
            f"metadata={expected_dimension}."
        )

    return index, metadata


def embed_question(model: SentenceTransformer, question: str) -> np.ndarray:
    """Encode one question and normalize it for cosine-similarity search."""
    vector = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    vector = np.asarray(vector, dtype="float32")

    if vector.ndim != 2 or vector.shape[0] != 1:
        raise RuntimeError("The embedding model returned an unexpected shape.")

    return vector


def matches_filters(
    document: dict[str, Any],
    doc_type: str | None,
    continuity: str | None,
) -> bool:
    """Apply optional document-type and continuity filters."""
    if doc_type and document.get("doc_type", "").lower() != doc_type.lower():
        return False

    if continuity:
        doc_continuity = (
            document.get("metadata", {}).get("continuity_id") or ""
        )
        if str(doc_continuity).lower() != continuity.lower():
            return False

    return True


def retrieve(
    question: str,
    model: SentenceTransformer,
    index: Any,
    metadata: dict[str, Any],
    top_k: int = 5,
    doc_type: str | None = None,
    continuity: str | None = None,
) -> list[dict[str, Any]]:
    """
    Return the highest-scoring matching documents.

    The index is small (193 documents), so search all vectors before applying
    filters. This avoids losing valid filtered results due to a small
    over-fetch window.
    """
    if not question.strip():
        raise ValueError("Question cannot be empty.")
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    query_vector = embed_question(model, question)

    if query_vector.shape[1] != index.d:
        raise ValueError(
            f"Query vector dimension {query_vector.shape[1]} does not match "
            f"FAISS index dimension {index.d}."
        )

    scores, positions = index.search(query_vector, index.ntotal)
    documents = metadata["documents"]

    results = []
    for score, position in zip(scores[0], positions[0]):
        if position < 0:
            continue

        document = documents[int(position)]
        if not matches_filters(document, doc_type, continuity):
            continue

        results.append({
            "score": float(score),
            "doc_id": document.get("doc_id"),
            "doc_type": document.get("doc_type"),
            "title": document.get("title"),
            "text": document.get("text"),
            "metadata": document.get("metadata", {}),
        })

        if len(results) == top_k:
            break

    return results


def print_results(question: str, results: list[dict[str, Any]]) -> None:
    """Print ranked retrieval results with score and provenance information."""
    print("\n" + "=" * 78)
    print(f"QUESTION: {question}")
    print("=" * 78)

    if not results:
        print("No matching documents found.")
        return

    for rank, result in enumerate(results, start=1):
        meta = result["metadata"]
        print(f"\n[{rank}] {result['title']}  |  {result['doc_type']}")
        print(f"    Similarity score: {result['score']:.4f}")
        print(f"    Document ID:      {result['doc_id']}")
        print(f"    Continuity:       {meta.get('continuity_id') or 'unassigned'}")
        print(f"    Provenance:       {meta.get('provenance', 'not specified')}")
        print(
            "    Verification:     "
            f"{meta.get('verification_status', meta.get('verify', 'not specified'))}"
        )
        print("-" * 78)
        print(result["text"])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Retrieve relevant ASK STARK knowledge documents."
    )
    parser.add_argument(
        "--question",
        type=str,
        help="A question to search. Omit to enter interactive question mode.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of results to display (default: 5).",
    )
    parser.add_argument(
        "--doc-type",
        choices=["movies", "characters", "events", "watch_notes", "glossary"],
        help="Optionally restrict results to one document type.",
    )
    parser.add_argument(
        "--continuity",
        type=str,
        help="Optionally restrict results to a continuity_id, e.g. mcu.",
    )
    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be at least 1.")

    print("ASK STARK — Retrieval")
    print("=" * 42)

    index, metadata = load_index_and_metadata()
    print(f"Loaded {index.ntotal} indexed documents.")
    print(f"Embedding model: {metadata.get('embedding_model', MODEL_NAME)}")
    print(f"Vector dimension: {index.d}")

    model = SentenceTransformer(MODEL_NAME)

    if args.question:
        results = retrieve(
            args.question, model, index, metadata,
            top_k=args.top_k,
            doc_type=args.doc_type,
            continuity=args.continuity,
        )
        print_results(args.question, results)
        return

    print("\nEnter a question. Type 'exit' to quit.")
    while True:
        try:
            question = input("\nASK STARK > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting retrieval.")
            break

        if question.lower() in {"exit", "quit"}:
            print("Exiting retrieval.")
            break
        if not question:
            print("Please enter a question.")
            continue

        results = retrieve(
            question, model, index, metadata,
            top_k=args.top_k,
            doc_type=args.doc_type,
            continuity=args.continuity,
        )
        print_results(question, results)


if __name__ == "__main__":
    main()
