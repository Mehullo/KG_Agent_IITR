"""
Phase 2 — Vector RAG Baseline (Mode 1: Hand-Code)
1. Hand-coded NumPy cosine similarity search (top-k).
2. FAISS IndexFlatIP / IndexFlatL2 comparison.
3. Gemini embeddings + baseline answer generation (to compare against GraphRAG later).
"""

import os
from pathlib import Path

import numpy as np
import faiss
import tiktoken
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "600"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))
MAX_CONTEXT_TOKENS = int(os.getenv("MAX_CONTEXT_TOKENS", "8000"))
ENCODING_NAME = os.getenv("ENCODING_NAME", "cl100k_base")


def compute_top_k(
    max_context_tokens: int = MAX_CONTEXT_TOKENS,
    chunk_size: int = CHUNK_SIZE,
    input_buffer: int = 1024,
) -> int:
    """Derive the default top-k chunk count that can fit within the context budget."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    #Remember: Chunks are number of tokens (of each document piece), account for input + output buffer.
    
    return max(1, (max_context_tokens - input_buffer) // chunk_size)


DEFAULT_TOP_K = compute_top_k(MAX_CONTEXT_TOKENS, CHUNK_SIZE, input_buffer=1024)


def cosine_similarity_top_k(
    query_vec: np.ndarray,
    doc_matrix: np.ndarray,
    k: int = DEFAULT_TOP_K,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute cosine similarity between query_vec (D,) and doc_matrix (N, D).
    Return (top_k_indices, top_k_scores) sorted descending by similarity.
    """
    k = min(k, doc_matrix.shape[0])
    if k <= 0:
        return np.array([], dtype=np.int64), np.array([], dtype=doc_matrix.dtype)

    # O(N*D): row-wise L2 norms (axis=1) and vectorized dot product against query.
    norm_doc = np.linalg.norm(doc_matrix, axis=1)
    norm_query = np.linalg.norm(query_vec, axis=0)
    dot_product = np.dot(doc_matrix, query_vec)
    # Guard against 0/0 -> NaN if any document or query vector is all zeros.
    denom = np.maximum(norm_doc * norm_query, 1e-12)
    
    similarity = dot_product / denom

    # O(N) Introselect + O(k log k) sort on winners, avoiding O(N log N) full argsort.
    top_k_indices = np.argpartition(similarity, -k)[-k:]
    top_k_indices = top_k_indices[np.argsort(similarity[top_k_indices])[::-1]]
    top_k_scores = similarity[top_k_indices]
    return top_k_indices, top_k_scores


def faiss_top_k(
    query_vec: np.ndarray,
    doc_matrix: np.ndarray,
    k: int = DEFAULT_TOP_K,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build a FAISS flat inner-product index on normalized vectors and return (indices, scores).
    """
    # FAISS requires C-contiguous float32 arrays; copy() avoids mutating caller inputs.
    docs_norm = np.ascontiguousarray(doc_matrix, dtype=np.float32).copy()
    query_norm = np.ascontiguousarray(query_vec.reshape(1, -1), dtype=np.float32).copy()

    k = min(k, docs_norm.shape[0])
    if k <= 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float32)

    # Inner product on L2-normalized unit vectors equals cosine similarity.
    faiss.normalize_L2(docs_norm)
    faiss.normalize_L2(query_norm)

    #docs added to index
    index = faiss.IndexFlatIP(docs_norm.shape[1])
    index.add(docs_norm)

    #based on index search, returns the top k indices and scores
    scores, indices = index.search(query_norm, k)
    return indices[0], scores[0]


def pack_chunks_to_context(
    chunks: list[str],
    ranked_indices: np.ndarray | list[int],
    max_tokens: int = MAX_CONTEXT_TOKENS,
    encoding_name: str = ENCODING_NAME,
    separator: str = "\n\n---\n\n",
    reserved_input_tokens: int = 512,
    output_buffer_tokens: int = 512,
) -> tuple[str, list[int], int]:
    """
    Greedily pack top-ranked chunks into a token budget (default 8K tokens),
    reserving space up front for prompt/query input tokens and an output buffer.
    Returns (packed_context, included_indices, total_tokens).
    """
    total_tokens = max(0, reserved_input_tokens) + max(0, output_buffer_tokens)
    if max_tokens <= 0 or total_tokens >= max_tokens:
        return "", [], total_tokens

    encoding = tiktoken.get_encoding(encoding_name)
    sep_tokens = len(encoding.encode(separator))

    selected_texts: list[str] = []
    included_indices: list[int] = []

    for raw_idx in ranked_indices:
        idx = int(raw_idx)
        chunk_text = chunks[idx]
        chunk_tokens = len(encoding.encode(chunk_text))
        needed_tokens = chunk_tokens + (sep_tokens if selected_texts else 0)

        if total_tokens + needed_tokens > max_tokens:
            break

        selected_texts.append(chunk_text)
        included_indices.append(idx)
        total_tokens += needed_tokens

    return separator.join(selected_texts), included_indices, total_tokens


if __name__ == "__main__":
    print(
        f"Config -> CHUNK_SIZE={CHUNK_SIZE}, CHUNK_OVERLAP={CHUNK_OVERLAP}, "
        f"MAX_CONTEXT_TOKENS={MAX_CONTEXT_TOKENS}, DEFAULT_TOP_K={DEFAULT_TOP_K}, "
        f"ENCODING_NAME={ENCODING_NAME}"
    )

    rng = np.random.default_rng(42)
    docs = rng.random((20, 64), dtype=np.float32)
    query = rng.random(64, dtype=np.float32)

    np_idx, np_scores = cosine_similarity_top_k(query, docs)
    fa_idx, fa_scores = faiss_top_k(query, docs)

    print("NumPy:", np_idx, np.round(np_scores, 6))
    print("FAISS:", fa_idx, np.round(fa_scores, 6))

    # Demo: pack ranked chunks into the configured MAX_CONTEXT_TOKENS budget
    sample_chunks = [f"Chunk {i}: " + ("graphrag context " * 10) for i in range(20)]
    packed, kept_ids, used_tokens = pack_chunks_to_context(sample_chunks, np_idx)
    print(f"\nPacked {len(kept_ids)} chunks: {kept_ids} | Tokens used: {used_tokens}/{MAX_CONTEXT_TOKENS}")
    print(packed[:120] + "...")
