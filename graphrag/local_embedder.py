"""
Local Embedding Helper (Mode 2: Boilerplate / Offline Testing)
Uses FastEmbed (ONNX Runtime) so we can test chunking + vector retrieval locally
without spending API quota. Automatically uses CUDAExecutionProvider when
available in onnxruntime-gpu, and falls back to CPUExecutionProvider otherwise.
"""

from __future__ import annotations

import importlib.util
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastembed import TextEmbedding

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
_REPO_DIR = Path(__file__).resolve().parent


def _load_module(module_name: str, filename: str):
    """Import sibling scripts whose filenames begin with digits (e.g. 01_chunker.py)."""
    path = _REPO_DIR / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def get_preferred_providers() -> list[str]:
    """Return ONNX Runtime providers preferring GPU (CUDA) with CPU fallback."""
    available = ort.get_available_providers()
    preferred = []
    if "CUDAExecutionProvider" in available:
        preferred.append("CUDAExecutionProvider")
    if "CPUExecutionProvider" in available:
        preferred.append("CPUExecutionProvider")
    return preferred or available


def create_embedder(model_name: str = DEFAULT_MODEL) -> tuple[TextEmbedding, list[str]]:
    """Initialize a FastEmbed model using the best available execution provider."""
    providers = get_preferred_providers()
    embedder = TextEmbedding(model_name=model_name, providers=providers)
    return embedder, providers


def embed_texts(embedder: TextEmbedding, texts: list[str]) -> np.ndarray:
    """Embed a list of strings into a float32 NumPy matrix of shape (N, D)."""
    if not texts:
        return np.empty((0, 0), dtype=np.float32)
    vectors = list(embedder.embed(texts))
    return np.asarray(vectors, dtype=np.float32)


if __name__ == "__main__":
    chunker = _load_module("chunker_01", "01_chunker.py")
    vector_rag = _load_module("vector_rag_02", "02_vector_rag.py")

    sample_doc = (
        "GraphRAG extracts entities and relationships from text chunks using an LLM, "
        "then builds a knowledge graph. Leiden community detection partitions that graph "
        "into hierarchical communities. Each community receives a bottom-up summary report "
        "used during global map-reduce question answering. "
        "Traditional vector RAG splits documents into overlapping token windows, embeds "
        "each chunk into a dense vector space, and retrieves the top-k nearest neighbors "
        "by cosine similarity. It excels at localized factoid queries but struggles with "
        "global sensemaking questions spanning the entire corpus. "
        "FAISS accelerates exact inner-product search using SIMD C++ kernels and scales "
        "to millions of vectors using approximate indexes such as IVF and HNSW."
    )

    chunks = chunker.chunk_text(sample_doc, chunk_size=50, overlap=10)
    print(f"Chunks created: {len(chunks)}")

    t0 = time.perf_counter()
    embedder, providers = create_embedder()
    print(f"Model: {DEFAULT_MODEL} | Providers: {providers}")

    doc_matrix = embed_texts(embedder, chunks)
    query = "How does GraphRAG answer global questions over an entire corpus?"
    query_vec = embed_texts(embedder, [query])[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000

    print(f"Doc matrix shape: {doc_matrix.shape} | Query shape: {query_vec.shape} | Time: {elapsed_ms:.1f} ms")

    k = min(3, len(chunks))
    np_idx, np_scores = vector_rag.cosine_similarity_top_k(query_vec, doc_matrix, k=k)
    fa_idx, fa_scores = vector_rag.faiss_top_k(query_vec, doc_matrix, k=k)

    print("NumPy:", np_idx, np.round(np_scores, 6))
    print("FAISS:", fa_idx, np.round(fa_scores, 6))
    print("\nTop retrieved chunk:")
    print(chunks[int(np_idx[0])])
