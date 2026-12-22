"""
Phase 2 — Token-Aware Sliding-Window Chunker (Mode 1: Hand-Code)
Paper Spec (Edge et al., 2025): 600-token chunks with 100-token overlap.
"""

import os
from pathlib import Path

import tiktoken
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "600"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))
GLEAN_CHUNK_SIZE = int(os.getenv("GLEAN_CHUNK_SIZE", "2400"))
GLEAN_CHUNK_OVERLAP = int(os.getenv("GLEAN_CHUNK_OVERLAP", "200"))
ENCODING_NAME = os.getenv("ENCODING_NAME", "cl100k_base")


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
    encoding_name: str = ENCODING_NAME,
) -> list[str]:
    """Split text into overlapping token windows matching the GraphRAG paper spec.

    Encodes the full document once in O(T) time and slices with stride
    (chunk_size - overlap) so entities and relationships spanning chunk
    boundaries are preserved across adjacent windows.
    """
    if chunk_size < 0 or overlap < 0:
            raise ValueError("chunk_size and overlap must be non-negative.")
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be greater than overlap.")
    encoding = tiktoken.get_encoding(encoding_name)
    tokens = encoding.encode(text)
    chunks = []
    # Stride < chunk_size creates a `overlap`-token buffer between consecutive chunks.
    for i in range(0, len(tokens), chunk_size - overlap):
        chunk = tokens[i:i + chunk_size]
        chunks.append(encoding.decode(chunk))
        # Stop once the current window reaches the end to avoid a redundant trailing tail chunk.
        if i + chunk_size >= len(tokens):
            break
    return chunks


def chunk_document_dual(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
    glean_chunk_size: int = GLEAN_CHUNK_SIZE,
    glean_overlap: int = GLEAN_CHUNK_OVERLAP,
    encoding_name: str = ENCODING_NAME,
) -> tuple[list[str], list[str]]:
    """
    Create both chunking passes in one call:
      1. extraction_chunks: fine-grained windows (default 600 tokens, 100 overlap).
      2. gleaning_chunks:   coarse windows (default 2400 tokens, 200 overlap) for
                            faster gleaning across ~4 extraction chunks at once.
    """
    extraction_chunks = chunk_text(text, chunk_size, overlap, encoding_name)
    gleaning_chunks = chunk_text(text, glean_chunk_size, glean_overlap, encoding_name)
    return extraction_chunks, gleaning_chunks


if __name__ == "__main__":
    sample = "GraphRAG builds a knowledge graph from text chunks. " * 260
    extraction_chunks, gleaning_chunks = chunk_document_dual(sample)
    print(
        f"Extraction chunks ({CHUNK_SIZE}/{CHUNK_OVERLAP}): {len(extraction_chunks)} | "
        f"Gleaning chunks ({GLEAN_CHUNK_SIZE}/{GLEAN_CHUNK_OVERLAP}): {len(gleaning_chunks)}"
    )
    for i, chunk in enumerate(extraction_chunks[:3]):
        print(f"  Extraction Chunk {i + 1} (chars {len(chunk)}): {chunk[:80]}...")
    for i, chunk in enumerate(gleaning_chunks[:2]):
        print(f"  Gleaning Chunk   {i + 1} (chars {len(chunk)}): {chunk[:80]}...")