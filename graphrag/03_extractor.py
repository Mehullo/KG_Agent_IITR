"""
Phase 2 — Entity & Relationship Extractor (LangChain + Local Ollama: qwen3.5:4b)
Uses `langchain_ollama.ChatOllama` with `.with_structured_output(..., method="json_schema")`
so local extraction is concise, type-safe, and easy to swap back to Gemini later.
"""

from __future__ import annotations

import os
import random
import time
from pathlib import Path
from typing import Callable, TypeVar

from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "10240"))
MAX_CONTEXT_TOKENS = int(os.getenv("MAX_CONTEXT_TOKENS", "8000"))

# --- Gemini config (commented out while running locally on Ollama) ---
# from google import genai
# from google.genai import types
# GEMINI_PROJECT = os.getenv("GEMINI_PROJECT", "dcoutreach")
# GEMINI_LOCATION = os.getenv("GEMINI_LOCATION", "global")
# GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

# Extraction prompt adapted from Edge et al. (2025), Appendix E.1
EXTRACTION_PROMPT = """
-Goal-
Given a text document that is potentially relevant to this activity and a list of entity types,
identify all entities of those types from the text and all relationships among the identified entities.

-Steps-
1. Identify all entities. For each identified entity, extract:
   - name: Name of the entity, capitalized (UPPERCASE for consistent deduplication).
   - entity_type: One of the following types: [{entity_types}].
   - description: Comprehensive description of the entity's attributes and activities based on the text.

2. From the entities identified in step 1, identify all pairs of (source, target) that are *clearly related*.
   For each pair of related entities, extract:
   - source: Name of the source entity (must match a name from step 1).
   - target: Name of the target entity (must match a name from step 1).
   - description: Explanation of why the source and target entities are related.
   - strength: Integer score from 1 (weak) to 10 (strong) indicating the relationship strength.

3. Return strictly valid JSON matching the requested schema. Do not invent facts outside the text.

-Entity Types-
{entity_types}

-Text-
{input_text}
""".strip()

DEFAULT_ENTITY_TYPES = ["ORGANIZATION", "PERSON", "TECHNOLOGY", "CONCEPT", "LOCATION", "EVENT"]

T = TypeVar("T")


# ---------------------------------------------------------------------------
# PART A: Pydantic Schemas
# ---------------------------------------------------------------------------
class ExtractedEntity(BaseModel):
    name: str = Field(..., min_length=1, description="Canonical UPPERCASE entity name.")
    entity_type: str = Field(..., min_length=1, description="Entity category.")
    description: str = Field(..., min_length=1, description="Grounded description from the text.")


class ExtractedRelationship(BaseModel):
    source: str = Field(..., min_length=1, description="UPPERCASE source entity name.")
    target: str = Field(..., min_length=1, description="UPPERCASE target entity name.")
    description: str = Field(..., min_length=1, description="Why source and target are related.")
    strength: int = Field(..., ge=1, le=10, description="Relationship strength from 1 to 10.")


class ChunkExtraction(BaseModel):
    entities: list[ExtractedEntity] = Field(default_factory=list)
    relationships: list[ExtractedRelationship] = Field(default_factory=list)


ChunkExtraction.model_rebuild()


# ---------------------------------------------------------------------------
# PART B: Retry with Exponential Backoff + Jitter
# ---------------------------------------------------------------------------
def call_with_retry(
    fn: Callable[[], T],
    max_retries: int = 3,
    #add some exponential backoff with randomness (jitter) to avoid hammering the API in case of transient failures
    base_delay: float = 1.0,
) -> T:
    """
    Retry transient failures (connection hiccups, timeouts, 429/5xx, occasional
    schema validation glitches) using exponential backoff + random jitter.
    """
    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            last_error = exc
            if attempt == max_retries:
                break
            delay = base_delay * (2 ** attempt) + random.uniform(0.0, 0.5)
            time.sleep(delay)
    assert last_error is not None
    raise last_error


# ---------------------------------------------------------------------------
# PART C: LangChain + Local Ollama Structured Extractor
# ---------------------------------------------------------------------------
def build_extractor_llm(
    model: str = OLLAMA_MODEL,
    base_url: str = OLLAMA_BASE_URL,
    num_ctx: int = OLLAMA_NUM_CTX,
):
    """
    Create a ChatOllama instance bound to ChunkExtraction JSON schema output.
    Ensures num_ctx is strictly larger than MAX_CONTEXT_TOKENS from .env.
    """
    effective_ctx = max(num_ctx, MAX_CONTEXT_TOKENS + 2048)
    llm = ChatOllama(
        model=model,
        base_url=base_url,
        temperature=0.0,
        num_ctx=effective_ctx,
        num_gpu=-1,  # Explicitly offload all transformer layers to the RTX 4050.
        keep_alive="30m",  # Keep model pinned in VRAM between runs to avoid cold-loads.
        repeat_penalty=1.0,  # Neutral penalty for cleaner, faster structured JSON.
        reasoning=False,  # Skip thinking tokens for faster, deterministic JSON extraction.
    )
    return llm.with_structured_output(ChunkExtraction, method="json_schema")


def extract_from_chunk(
    text: str,
    entity_types: list[str] | None = None,
    extractor_llm=None,
) -> ChunkExtraction:
    """Extract entities and relationships from a text chunk as a ChunkExtraction."""
    types_str = ", ".join(entity_types or DEFAULT_ENTITY_TYPES)
    prompt = EXTRACTION_PROMPT.format(entity_types=types_str, input_text=text)
    structured_llm = extractor_llm or build_extractor_llm()
    return call_with_retry(lambda: structured_llm.invoke(prompt))


# ---------------------------------------------------------------------------
# COMMENTED OUT: Gemini Vertex AI Structured Extraction (for later comparison)
# ---------------------------------------------------------------------------
# def extract_from_chunk_gemini(
#     client: genai.Client,
#     text: str,
#     entity_types: list[str] | None = None,
#     model: str = GEMINI_MODEL,
# ) -> ChunkExtraction:
#     types_str = ", ".join(entity_types or DEFAULT_ENTITY_TYPES)
#     prompt = EXTRACTION_PROMPT.format(entity_types=types_str, input_text=text)
#
#     def _request() -> ChunkExtraction:
#         response = client.models.generate_content(
#             model=model,
#             contents=prompt,
#             config=types.GenerateContentConfig(
#                 response_mime_type="application/json",
#                 response_schema=ChunkExtraction,
#                 temperature=0.0,
#             ),
#         )
#         return ChunkExtraction.model_validate_json(response.text)
#
#     return call_with_retry(_request)


if __name__ == "__main__":
    sample_chunks = [
        (
            "Microsoft Research developed GraphRAG, led by Darren Edge, to improve "
            "sensemaking over large private text corpora. Unlike standard Vector RAG, "
            "GraphRAG extracts entities and relationships from overlapping text chunks "
            "and organizes them into a weighted knowledge graph."
        ),
        (
            "To summarize global themes across the entire corpus, GraphRAG applies the "
            "Leiden Algorithm to partition the knowledge graph into hierarchical communities. "
            "Each community receives a bottom-up summary report generated by an LLM, which "
            "Darren Edge and his team found outperforms Vector RAG on global questions."
        ),
        (
            "For retrieval baselines, engineers often pair dense embeddings with FAISS "
            "for fast approximate nearest neighbor search, or use NumPy cosine similarity "
            "on smaller datasets. In contrast, GraphRAG executes parallel map-reduce queries "
            "over community reports to synthesize answers grounded in multiple documents."
        ),
    ]

    effective_ctx = max(OLLAMA_NUM_CTX, MAX_CONTEXT_TOKENS + 2048)
    print(
        f"Using LangChain ChatOllama: {OLLAMA_MODEL} | num_ctx={effective_ctx} "
        f"(MAX_CONTEXT_TOKENS={MAX_CONTEXT_TOKENS}) | num_gpu=-1 | keep_alive=30m"
    )
    extractor = build_extractor_llm()

    total_start = time.perf_counter()
    for i, chunk in enumerate(sample_chunks, start=1):
        t0 = time.perf_counter()
        result = extract_from_chunk(chunk, extractor_llm=extractor)
        elapsed = time.perf_counter() - t0
        print(
            f"\n--- Chunk {i}/{len(sample_chunks)} | {elapsed:.2f}s | "
            f"{len(result.entities)} entities, {len(result.relationships)} relationships ---"
        )
        print(result.model_dump_json(indent=2))

    print(f"\nTotal time for {len(sample_chunks)} chunks: {time.perf_counter() - total_start:.2f}s")

    # --- Gemini runner (commented out) ---
    # client = genai.Client(
    #     vertexai=True,
    #     project=GEMINI_PROJECT,
    #     location=GEMINI_LOCATION,
    # )
    # result = extract_from_chunk_gemini(client, sample_text)
    # print(result.model_dump_json(indent=2))
