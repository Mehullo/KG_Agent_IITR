"""
Phase 2 — Token-Aware & Structure-Aware Hierarchical Chunker
Paper Spec (Edge et al., 2025): 600-token chunks with 100-token overlap.

Provides:
  1. `chunk_text`: Token-aware sliding-window chunker (600 tokens, 100 overlap).
     Serves both as the baseline and as the fallback chunker for:
       - Fragile / unstructured text (e.g., raw PDF dumps with broken line wraps,
         multi-column layouts, footnotes, or OCR noise).
       - Any single paragraph exceeding `chunk_size` (600 tokens).
  2. `chunk_text_hierarchical`: Structure-aware chunker that:
       - Parses Markdown heading hierarchies and prepends zero-cost hierarchical
         breadcrumbs (`[Doc Title > Section 2 > Subsection 2.1]`) to every chunk.
       - Splits on headings & paragraphs and merges tiny adjacent blocks up to `chunk_size`.
       - Falls back to `chunk_text` (600/100) for fragile PDF-like text or
         paragraphs exceeding `chunk_size`.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path

import tiktoken
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

logger = logging.getLogger(__name__)
# Collects non-fatal empty-input / fallback notices so callers can display them after a batch run.
_CHUNKING_WARNINGS: list[str] = []


def _record_warning(message: str) -> None:
    """Log a warning immediately and store it for end-of-run summary display."""
    _CHUNKING_WARNINGS.append(message)
    logger.warning(message)


def get_chunking_warnings(clear: bool = False) -> list[str]:
    """Return recorded chunking warnings (optionally clearing the buffer)."""
    warnings = list(_CHUNKING_WARNINGS)
    if clear:
        _CHUNKING_WARNINGS.clear()
    return warnings

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "600"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))
ENCODING_NAME = os.getenv("ENCODING_NAME", "cl100k_base")

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_TERMINAL_PUNCT_RE = re.compile(r'[.!?:"\'\)\]]\s*$')


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
    encoding_name: str = ENCODING_NAME,
    prefix: str = "",
) -> list[str]:
    """Split text into overlapping token windows matching the GraphRAG paper spec.

    Encodes the full document once in O(T) time and slices with stride
    (chunk_size - overlap) so entities and relationships spanning chunk
    boundaries are preserved across adjacent windows.

    If `prefix` is provided (e.g. a `[Doc > Section]` breadcrumb), its token
    length is deducted from `chunk_size` and it is prepended to every chunk.
    """
    if chunk_size <= 0 or overlap < 0:
        raise ValueError("chunk_size must be positive and overlap non-negative.")
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be greater than overlap.")
    encoding = tiktoken.get_encoding(encoding_name)
    tokens = encoding.encode(text)
    if not tokens:
        label = prefix.strip() or "<no breadcrumb>"
        _record_warning(f"chunk_text received empty/0-token input ({label}); returning [].")
        return []

    prefix_tokens = len(encoding.encode(prefix)) if prefix else 0
    body_budget = max(32, chunk_size - prefix_tokens) if prefix else chunk_size
    effective_overlap = min(overlap, max(0, body_budget - 1)) if prefix else overlap

    chunks = []
    # Stride < body_budget creates an `effective_overlap`-token buffer between consecutive chunks.
    for i in range(0, len(tokens), body_budget - effective_overlap):
        chunk = tokens[i : i + body_budget]
        chunks.append(f"{prefix}{encoding.decode(chunk)}")
        # Stop once the current window reaches the end to avoid a redundant trailing tail chunk.
        if i + body_budget >= len(tokens):
            break
    return chunks


def _format_breadcrumb(doc_title: str | None, heading_titles: list[str]) -> str:
    """Build zero-cost hierarchical breadcrumb: `[Doc Title > Section > Subsection]`."""
    parts: list[str] = []
    if doc_title and doc_title.strip():
        parts.append(doc_title.strip())
    parts.extend(h.strip() for h in heading_titles if h.strip())
    return f"[{' > '.join(parts)}]" if parts else ""


def _parse_markdown_sections(text: str) -> tuple[list[tuple[list[str], str]], bool]:
    """
    Split `text` into `(heading_path, section_body)` pairs and report whether
    any Markdown headings were found.
    Maintains a stack of active headings (# .. ######) so nested subsections
    inherit parent heading context.
    """
    sections: list[tuple[list[str], str]] = []
    heading_stack: list[tuple[int, str]] = []
    current_lines: list[str] = []
    has_headings = False

    def _flush() -> None:
        body = "\n".join(current_lines).strip()
        if body:
            sections.append(([title for _, title in heading_stack], body))

    for line in text.splitlines():
        match = _HEADING_RE.match(line.strip())
        if match:
            has_headings = True
            _flush()
            current_lines = []
            level = len(match.group(1))
            title = match.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
        else:
            current_lines.append(line)

    _flush()
    return sections, has_headings


def _looks_like_fragile_text(
    text: str,
    has_headings: bool,
    encoding: tiktoken.Encoding,
    chunk_size: int,
) -> bool:
    """
    Heuristic to detect raw PDF / OCR-like text where structure-aware parsing is
    fragile (no Markdown headings + either no paragraph breaks on a long doc, or
    a high ratio of mid-sentence hard line wraps).
    """
    if has_headings:
        return False

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    total_tokens = len(encoding.encode(text))

    # Case 1: Long wall of text with no paragraph breaks at all.
    if len(paragraphs) <= 1 and total_tokens > chunk_size:
        return True

    # Case 2: Raw PDF hard-wrapped / multi-column lines breaking mid-sentence.
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 6:
        broken_wraps = 0
        for prev, nxt in zip(lines, lines[1:]):
            if not _TERMINAL_PUNCT_RE.search(prev) and nxt and nxt[0].islower():
                broken_wraps += 1
        if broken_wraps / (len(lines) - 1) >= 0.5:
            return True

    return False


def chunk_text_hierarchical(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
    doc_title: str | None = None,
    encoding_name: str = ENCODING_NAME,
    fallback_on_fragile: bool = True,
    merge_small_chunks: bool = True,
) -> list[str]:
    """
    Structure-aware / hierarchical chunker with zero-cost breadcrumb injection:
      1. If `fallback_on_fragile=True` and the text looks like raw/fragile PDF
         output (no headings, broken line wraps or no paragraph breaks), falls
         back directly to token-window `chunk_text` (600/100) with `[Doc Title]`.
      2. Otherwise splits by Markdown headings -> paragraphs.
      3. Any single paragraph exceeding `chunk_size` (600 tokens) is broken down
         via `chunk_text(..., prefix=prefix)` with its
         `[Doc Title > Section > Subsection]` breadcrumb pinned to every piece.
      4. If `merge_small_chunks=True`, greedily merges consecutive small chunks
         up to `chunk_size` (600 tokens) so small paragraphs/sections don't
         trigger unnecessarily many LLM calls, while preserving every section's
         breadcrumb header.
    """
    if chunk_size <= 0 or overlap < 0:
        raise ValueError("chunk_size must be positive and overlap non-negative.")
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be greater than overlap.")
    if not text or not text.strip():
        _record_warning(
            f"chunk_text_hierarchical received empty/whitespace input (doc_title={doc_title!r}); returning []."
        )
        return []

    encoding = tiktoken.get_encoding(encoding_name)
    sections, has_headings = _parse_markdown_sections(text)
    if not sections:
        _record_warning(
            f"chunk_text_hierarchical found no body content after parsing headings (doc_title={doc_title!r}); returning []."
        )
        return []

    # Fallback 1: Fragile / unstructured PDF-like text -> token-window chunking.
    if fallback_on_fragile and _looks_like_fragile_text(text, has_headings, encoding, chunk_size):
        doc_crumb = _format_breadcrumb(doc_title, [])
        doc_prefix = f"{doc_crumb}\n" if doc_crumb else ""
        return chunk_text(text.strip(), chunk_size, overlap, encoding_name, prefix=doc_prefix)

    # Primary path: Structure-aware heading + paragraph packing.
    emitted: list[str] = []
    for heading_path, body in sections:
        breadcrumb = _format_breadcrumb(doc_title, heading_path)
        prefix = f"{breadcrumb}\n" if breadcrumb else ""
        prefix_tokens = len(encoding.encode(prefix)) if prefix else 0
        body_budget = max(32, chunk_size - prefix_tokens)

        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        buf: list[str] = []
        buf_tokens = 0

        def _flush_buf() -> None:
            nonlocal buf, buf_tokens
            if buf:
                emitted.append(f"{prefix}" + "\n\n".join(buf))
                buf, buf_tokens = [], 0

        for para in paragraphs:
            para_tokens = len(encoding.encode(para))

            # Fallback 2: Paragraph > chunk_size (600 tokens) -> break with chunk_text (600/100).
            if para_tokens > body_budget:
                _flush_buf()
                emitted.extend(
                    chunk_text(para, chunk_size, overlap, encoding_name, prefix=prefix)
                )
                continue

            if buf and buf_tokens + para_tokens + 2 > body_budget:
                _flush_buf()
                buf = [para]
                buf_tokens = para_tokens
            else:
                buf.append(para)
                buf_tokens += para_tokens

        _flush_buf()

    if not merge_small_chunks:
        return emitted

    # Final pass: greedily pack consecutive small chunks up to `chunk_size` (600 tok)
    # so short sections/paragraphs don't cause unnecessary LLM calls.
    merged: list[str] = []
    for chunk_str in emitted:
        if (
            merged
            and len(encoding.encode(merged[-1] + "\n\n" + chunk_str)) <= chunk_size
        ):
            merged[-1] = merged[-1] + "\n\n" + chunk_str
        else:
            merged.append(chunk_str)

    return merged


if __name__ == "__main__":
    enc = tiktoken.get_encoding(ENCODING_NAME)

    # 1. Clean Markdown with nested headings + tiny subsection
    sample_md = """
# Architecture
Microsoft Research developed GraphRAG, led by Darren Edge, to improve sensemaking
over large private text corpora. The framework extracts entities and relationships
from text chunks and organizes them into a weighted knowledge graph.

## Community Detection
To summarize global themes across the entire corpus, GraphRAG applies the Leiden
Algorithm to partition the knowledge graph into hierarchical communities.

### Tiny Note
Each community receives a bottom-up summary report.

## Retrieval Baselines
For retrieval baselines, engineers often pair dense embeddings with FAISS for fast
approximate nearest neighbor search, or use NumPy cosine similarity on smaller datasets.
""".strip()

    md_chunks = chunk_text_hierarchical(
        sample_md, chunk_size=120, overlap=20, doc_title="GraphRAG Paper"
    )
    print(f"=== 1. Structured Markdown ({len(md_chunks)} chunks) ===")
    for i, c in enumerate(md_chunks, start=1):
        print(f"\n--- Chunk {i} ({len(enc.encode(c))} tok) ---\n{c}")

    # 1b. Multiple small sections (~100 tok each) packed close to 600-token limit
    small_sections = "\n\n".join(
        f"## Section {k}\n" + ("GraphRAG extracts structured entities and relationships. " * 12)
        for k in range(1, 6)
    )
    packed_chunks = chunk_text_hierarchical(small_sections, doc_title="Small Sections Doc")
    print(f"\n=== 1b. Small Sections Packing (5 sections -> {len(packed_chunks)} chunk(s), limit=600) ===")
    for i, c in enumerate(packed_chunks, start=1):
        print(f"  Chunk {i}: {len(enc.encode(c))} tok")

    # 2. Oversized paragraph (>600 tokens) -> fallback to chunk_text (600/100)
    big_para = "# Long Section\n" + ("GraphRAG builds a weighted knowledge graph from text. " * 90)
    big_chunks = chunk_text_hierarchical(big_para, doc_title="GraphRAG Paper")
    print(f"\n=== 2. Oversized Paragraph Fallback ({len(big_chunks)} chunks, 600/100) ===")
    for i, c in enumerate(big_chunks, start=1):
        print(f"  Chunk {i}: {len(enc.encode(c))} tok | header={c.splitlines()[0]}")

    # 3. Fragile raw PDF text (broken line wraps, no headings) -> fallback to chunk_text (600/100)
    fragile_pdf = "\n".join(
        [
            "Microsoft Research developed GraphRAG to improve",
            "sensemaking over large private text corpora where",
            "standard vector retrieval struggles to aggregate",
            "global themes across many disparate documents in",
            "an enterprise knowledge base with complex",
            "relationships spanning multiple sections and",
            "tables extracted with noisy OCR line breaks.",
        ]
        * 15
    )
    pdf_chunks = chunk_text_hierarchical(fragile_pdf, doc_title="Raw PDF Dump")
    print(f"\n=== 3. Fragile PDF Fallback ({len(pdf_chunks)} chunks, 600/100) ===")
    for i, c in enumerate(pdf_chunks, start=1):
        print(f"  Chunk {i}: {len(enc.encode(c))} tok | header={c.splitlines()[0]}")

    # 4. Empty-input logging demo
    _ = chunk_text("")
    _ = chunk_text_hierarchical("# Only Heading\n   ", doc_title="Empty Body Doc")

    warnings = get_chunking_warnings(clear=True)
    if warnings:
        print(f"\n=== Chunking Warnings Summary ({len(warnings)}) ===")
        for w in warnings:
            print(f"  - {w}")
