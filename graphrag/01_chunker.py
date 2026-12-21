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


if __name__ == "__main__":
    sample = "GraphRAG builds a knowledge graph from text chunks. " * 20
    chunks = chunk_text(sample, 50, 10)
    print(f"Number of chunks: {len(chunks)}, Number of tokens in all chunks: {sum(len(chunk) for chunk in chunks)}")
    for i, chunk in enumerate(chunks):
        print(f"Chunk {i + 1} (length {len(chunk)}): {chunk[:99]}...")