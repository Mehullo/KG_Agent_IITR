"""
Phase 2 — Vector RAG Baseline (Mode 1: Hand-Code)
1. Hand-coded NumPy cosine similarity search (top-k).
2. FAISS IndexFlatIP / IndexFlatL2 comparison.
3. Gemini embeddings + baseline answer generation (to compare against GraphRAG later).
"""

import numpy as np
import faiss


def cosine_similarity_top_k(
    query_vec: np.ndarray,
    doc_matrix: np.ndarray,
    k: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute cosine similarity between query_vec (D,) and doc_matrix (N, D).
    Return (top_k_indices, top_k_scores) sorted descending by similarity.
    """
    pass


def faiss_top_k(
    query_vec: np.ndarray,
    doc_matrix: np.ndarray,
    k: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build a FAISS flat inner-product index on normalized vectors and return (indices, scores).
    """
    pass


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    docs = rng.random((10, 64), dtype=np.float32)
    query = rng.random(64, dtype=np.float32)
    # Test both functions and verify indices + scores match!
