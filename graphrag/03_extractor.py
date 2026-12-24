"""
Phase 2 — Entity & Relationship Extractor with In-Chat Logit-Gated Gleaning
Uses native `ollama.Client.chat(...)` so every chunk runs in a single multi-turn
chat session (reusing Ollama's KV-cache across extraction, the YES/NO logprob
gate, and gleaning continuation).

Gleaning flow (Edge et al., 2025, Sec. 3.1.2 & Appendix A.2):
  1. Turn 1: Extract entities & relationships (with per-relationship `confidence` in [0, 1]).
  2. Turn 2: Ask whether any entities/relationships were missed (`YES`/`NO`),
             reading the first-token `logprobs` to compute P(YES) vs P(NO).
  3. Turn 3 (only if YES): In the SAME chat (KV-cache hit), ask for the missed
             items with confidence scores and merge unique additions.
  4. Filter: Drop any relationship whose `confidence < CONFIDENCE_THRESHOLD` (from `.env`).
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path

import ollama
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "10240"))
MAX_CONTEXT_TOKENS = int(os.getenv("MAX_CONTEXT_TOKENS", "8000"))
MAX_GLEANINGS = int(os.getenv("MAX_GLEANINGS", "1"))
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.4"))
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"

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
   - confidence: Float score from 0.0 (uncertain/implied) to 1.0 (explicitly stated in the text).

2. From the entities identified in step 1, identify all pairs of (source, target) that are *clearly related*.
   For each pair of related entities, extract:
   - source: Name of the source entity (must match a name from step 1).
   - target: Name of the target entity (must match a name from step 1).
   - description: Explanation of why the source and target entities are related.
   - strength: Integer score from 1 (weak) to 10 (strong) indicating the relationship strength.
   - confidence: Float score from 0.0 (uncertain/implied) to 1.0 (explicitly stated in the text).

3. Return strictly valid JSON matching the requested schema. Do not invent facts outside the text.

-Entity Types-
{entity_types}

-Text-
{input_text}
""".strip()

GLEAN_CHECK_PROMPT = (
    "Were any entities or relationships from the text missed in your previous extraction? "
    "Answer with strictly one word: YES or NO."
)

GLEAN_CONTINUE_PROMPT = (
    "MANY entities and relationships were missed in your previous extraction. "
    "Review the same text above and return ONLY the *missed* entities and relationships. "
    "Do NOT repeat items you already extracted. Reuse exact canonical UPPERCASE names when "
    "referencing existing entities. For every missed entity, include a `confidence` float (0.0-1.0). "
    "For every missed relationship, include a `strength` integer (1-10) and a `confidence` "
    "float (0.0-1.0) reflecting how clearly the text supports the relationship. "
    "Return strictly valid JSON matching the requested schema."
)

DEFAULT_ENTITY_TYPES = ["ORGANIZATION", "PERSON", "TECHNOLOGY", "CONCEPT", "LOCATION", "EVENT"]


# ---------------------------------------------------------------------------
# PART A: Pydantic Schemas
# ---------------------------------------------------------------------------
class ExtractedEntity(BaseModel):
    name: str = Field(..., min_length=1, description="Canonical UPPERCASE entity name.")
    entity_type: str = Field(..., min_length=1, description="Entity category.")
    description: str = Field(..., min_length=1, description="Grounded description from the text.")
    confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Confidence score from 0.0 (uncertain) to 1.0 (explicitly stated).",
    )


class ExtractedRelationship(BaseModel):
    source: str = Field(..., min_length=1, description="UPPERCASE source entity name.")
    target: str = Field(..., min_length=1, description="UPPERCASE target entity name.")
    description: str = Field(..., min_length=1, description="Why source and target are related.")
    strength: int = Field(..., ge=1, le=10, description="Relationship strength from 1 to 10.")
    confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Confidence score from 0.0 (uncertain) to 1.0 (explicitly stated).",
    )


class ChunkExtraction(BaseModel):
    entities: list[ExtractedEntity] = Field(default_factory=list)
    relationships: list[ExtractedRelationship] = Field(default_factory=list)


ChunkExtraction.model_rebuild()


# ---------------------------------------------------------------------------
# PART B: Ollama Client, Logit Gate & Confidence Filtering
# ---------------------------------------------------------------------------
def build_ollama_client(base_url: str = OLLAMA_BASE_URL) -> ollama.Client:
    """Create a native Ollama client for KV-cached multi-turn chat and logprobs."""
    return ollama.Client(host=base_url)


def _base_options(num_ctx: int = OLLAMA_NUM_CTX) -> dict:
    """Shared generation options pinned to GPU with neutral repeat penalty."""
    return {
        "temperature": 0.0,
        "num_ctx": max(num_ctx, MAX_CONTEXT_TOKENS),
        "num_gpu": -1,  # Offload all transformer layers to the RTX 4050.
        "repeat_penalty": 1.0,
    }


def _chat_with_retry(
    client: ollama.Client,
    *,
    model: str,
    messages: list[dict],
    options: dict,
    response_format: dict | None = None,
    logprobs: bool = False,
    top_logprobs: int | None = None,
    max_attempts: int = 3,
):
    """Call `client.chat` with exponential backoff + jitter on transient errors."""
    last_err: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            kwargs: dict = {
                "model": model,
                "messages": messages,
                "think": False,  # Skip reasoning tokens for fast deterministic output.
                "keep_alive": "30m",  # Pin model in VRAM to avoid cold-load latency.
                "options": options,
            }
            if response_format is not None:
                kwargs["format"] = response_format
            if logprobs:
                kwargs["logprobs"] = True
                if top_logprobs is not None:
                    kwargs["top_logprobs"] = top_logprobs
            return client.chat(**kwargs)
        except Exception as exc:
            last_err = exc
            if attempt == max_attempts:
                break
            sleep_s = (0.5 * (2 ** (attempt - 1))) + random.uniform(0.0, 0.25)
            time.sleep(sleep_s)
    raise RuntimeError(f"Ollama chat failed after {max_attempts} attempts: {last_err}") from last_err


def filter_extraction_by_confidence(
    extraction: ChunkExtraction,
    threshold: float = CONFIDENCE_THRESHOLD,
) -> tuple[ChunkExtraction, int, int]:
    """
    Post-gleaning confidence filter:
      - Drop any entity with `confidence < threshold`.
      - Drop any relationship with `confidence < threshold` OR referencing a dropped entity.
    Returns (filtered_extraction, dropped_entities_count, dropped_relationships_count).
    """
    dropped_entity_names = {
        e.name.strip().upper()
        for e in extraction.entities
        if e.confidence < threshold
    }
    kept_entities = [e for e in extraction.entities if e.confidence >= threshold]
    kept_rels = [
        r
        for r in extraction.relationships
        if r.confidence >= threshold
        and r.source.strip().upper() not in dropped_entity_names
        and r.target.strip().upper() not in dropped_entity_names
    ]
    dropped_e = len(extraction.entities) - len(kept_entities)
    dropped_r = len(extraction.relationships) - len(kept_rels)
    return ChunkExtraction(entities=kept_entities, relationships=kept_rels), dropped_e, dropped_r


def _merge_chunk_additions(
    base: ChunkExtraction,
    additions: ChunkExtraction,
) -> tuple[ChunkExtraction, int, int]:
    """Merge unique entities and (source, target) relationships into `base`."""
    seen_entities = {e.name.strip().upper() for e in base.entities}
    seen_rels = {(r.source.strip().upper(), r.target.strip().upper()) for r in base.relationships}

    entities = list(base.entities)
    relationships = list(base.relationships)
    new_e = 0
    new_r = 0

    for ent in additions.entities:
        key = ent.name.strip().upper()
        if key not in seen_entities:
            entities.append(ent)
            seen_entities.add(key)
            new_e += 1

    for rel in additions.relationships:
        pair = (rel.source.strip().upper(), rel.target.strip().upper())
        if pair not in seen_rels:
            relationships.append(rel)
            seen_rels.add(pair)
            new_r += 1

    return ChunkExtraction(entities=entities, relationships=relationships), new_e, new_r


def check_missed_with_logprobs(
    client: ollama.Client,
    messages: list[dict],
    model: str = OLLAMA_MODEL,
    num_ctx: int = OLLAMA_NUM_CTX,
) -> tuple[bool, float | None, float | None, str]:
    """
    Ask the LLM in the SAME chat whether any entities/relationships were missed.
    Uses first-token `logprobs` to compare P(YES) vs P(NO) (normalised over YES/NO mass).
    Falls back to text matching if the model/server omits logprobs.
    """
    messages.append({"role": "user", "content": GLEAN_CHECK_PROMPT})
    check_options = {**_base_options(num_ctx), "num_predict": 1}
    response = _chat_with_retry(
        client,
        model=model,
        messages=messages,
        options=check_options,
        logprobs=True,
        top_logprobs=10,
    )

    raw_text = (response.message.content or "").strip()
    messages.append({"role": "assistant", "content": raw_text or "NO"})

    # Parse first-token logprobs for YES vs NO probability mass.
    yes_prob = 0.0
    no_prob = 0.0
    token_logprobs = getattr(response, "logprobs", None) or []
    if token_logprobs:
        first_pos = token_logprobs[0]
        candidates = getattr(first_pos, "top_logprobs", None) or [first_pos]
        for cand in candidates:
            tok = getattr(cand, "token", "") or ""
            lp = getattr(cand, "logprob", None)
            if lp is None:
                continue
            upper = tok.strip().upper()
            if not upper:
                continue
            prob = math.exp(lp)
            if upper.startswith("Y"):
                yes_prob += prob
            elif upper.startswith("N"):
                no_prob += prob

    total = yes_prob + no_prob
    if total > 0.0:
        p_yes = yes_prob / total
        p_no = no_prob / total
        return (p_yes > p_no), p_yes, p_no, raw_text

    # Fallback when logprobs aren't returned by the backend.
    return raw_text.upper().startswith("YES"), None, None, raw_text


def extract_and_glean_chunk(
    text: str,
    entity_types: list[str] | None = None,
    client: ollama.Client | None = None,
    model: str = OLLAMA_MODEL,
    num_ctx: int = OLLAMA_NUM_CTX,
    max_gleanings: int = MAX_GLEANINGS,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
) -> tuple[ChunkExtraction, dict]:
    """
    Run Pass 1 extraction and up to `max_gleanings` in-chat logit-gated gleaning rounds
    on a single chunk, reusing the same `messages` list for Ollama KV-cache hits.

    Returns (extraction, stats_dict).
    """
    ollama_client = client or build_ollama_client()
    schema = ChunkExtraction.model_json_schema()
    types_str = ", ".join(entity_types or DEFAULT_ENTITY_TYPES)
    prompt = EXTRACTION_PROMPT.format(entity_types=types_str, input_text=text)

    # Turn 1: Initial extraction
    messages: list[dict] = [{"role": "user", "content": prompt}]
    base_opts = _base_options(num_ctx)
    resp = _chat_with_retry(
        ollama_client,
        model=model,
        messages=messages,
        options=base_opts,
        response_format=schema,
    )
    raw_json = resp.message.content or "{}"
    messages.append({"role": "assistant", "content": raw_json})
    merged = ChunkExtraction.model_validate_json(raw_json)

    stats = {
        "pass1_entities": len(merged.entities),
        "pass1_rels": len(merged.relationships),
        "glean_checks": [],
        "gleaned_entities": 0,
        "gleaned_rels": 0,
        "dropped_low_conf_entities": 0,
        "dropped_low_conf_rels": 0,
    }

    # Turns 2+: Same-chat YES/NO logit gate -> conditional gleaning continuation
    for round_idx in range(1, max_gleanings + 1):
        should_glean, p_yes, p_no, raw_vote = check_missed_with_logprobs(
            ollama_client, messages, model=model, num_ctx=num_ctx
        )
        stats["glean_checks"].append(
            {
                "round": round_idx,
                "should_glean": should_glean,
                "p_yes": round(p_yes, 4) if p_yes is not None else None,
                "p_no": round(p_no, 4) if p_no is not None else None,
                "raw": raw_vote,
            }
        )
        if not should_glean:
            break

        messages.append({"role": "user", "content": GLEAN_CONTINUE_PROMPT})
        glean_resp = _chat_with_retry(
            ollama_client,
            model=model,
            messages=messages,
            options=base_opts,
            response_format=schema,
        )
        glean_json = glean_resp.message.content or "{}"
        messages.append({"role": "assistant", "content": glean_json})
        missed = ChunkExtraction.model_validate_json(glean_json)

        merged, new_e, new_r = _merge_chunk_additions(merged, missed)
        stats["gleaned_entities"] += new_e
        stats["gleaned_rels"] += new_r
        if new_e == 0 and new_r == 0:
            break

    # Post-gleaning confidence filter: drop entities & relationships with confidence < threshold
    merged, dropped_e, dropped_r = filter_extraction_by_confidence(
        merged, threshold=confidence_threshold
    )
    stats["dropped_low_conf_entities"] = dropped_e
    stats["dropped_low_conf_rels"] = dropped_r

    return merged, stats


def extract_from_chunk(
    text: str,
    entity_types: list[str] | None = None,
    client: ollama.Client | None = None,
    max_gleanings: int = MAX_GLEANINGS,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
) -> ChunkExtraction:
    """Convenience wrapper returning only the final filtered ChunkExtraction."""
    extraction, _ = extract_and_glean_chunk(
        text,
        entity_types=entity_types,
        client=client,
        max_gleanings=max_gleanings,
        confidence_threshold=confidence_threshold,
    )
    return extraction


def save_extraction(
    chunk_extractions: list[ChunkExtraction],
    filepath: Path,
    source_text: str = "",
    chunks: list[str] | None = None,
    glean_stats: list[dict] | None = None,
) -> Path:
    """
    Persist per-chunk extraction results (preserving cross-chunk duplicates so
    04_graph_builder.py can aggregate descriptions and count edge occurrences).
    """
    filepath.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": OLLAMA_MODEL,
        "max_gleanings": MAX_GLEANINGS,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "source_text": source_text,
        "num_chunks": len(chunks) if chunks is not None else len(chunk_extractions),
        "chunks": chunks or [],
        "glean_stats": glean_stats or [],
        "chunk_extractions": [ext.model_dump() for ext in chunk_extractions],
    }
    filepath.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return filepath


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
#     response = client.models.generate_content(
#         model=model,
#         contents=prompt,
#         config=types.GenerateContentConfig(
#             response_mime_type="application/json",
#             response_schema=ChunkExtraction,
#             temperature=0.0,
#         ),
#     )
#     return ChunkExtraction.model_validate_json(response.text)


if __name__ == "__main__":
    import importlib.util
    import sys

    chunker_path = Path(__file__).resolve().parent / "01_chunker.py"
    spec = importlib.util.spec_from_file_location("chunker_01", chunker_path)
    chunker = importlib.util.module_from_spec(spec)
    sys.modules["chunker_01"] = chunker
    spec.loader.exec_module(chunker)

    sample_doc = (
        "# GraphRAG Architecture and Motivation\n"
        "Microsoft Research developed GraphRAG, led by Darren Edge and Ha Trinh, to support "
        "global sensemaking over large private text corpora where conventional Vector RAG fails. "
        "While Vector RAG excels at localized fact retrieval using dense embeddings and nearest-neighbor "
        "search, it cannot synthesize high-level themes across an entire dataset. GraphRAG solves this "
        "by building a two-stage graph index: first extracting an entity knowledge graph from 600-token "
        "text chunks with 100-token overlaps, and then pre-generating hierarchical community summaries.\n\n"
        "## Entity Extraction and Self-Reflection Gleaning\n"
        "During indexing, GPT-4-turbo extracts named entities, their types, and descriptions, along with "
        "relationships between clearly related entities. Longer text chunks reduce API calls but suffer "
        "from degraded recall due to the Lost-in-the-Middle effect. To recover missed entities without "
        "shrinking chunk size excessively, GraphRAG applies multi-turn self-reflection gleaning, using "
        "a logit-biased YES/NO check to decide whether to ask the LLM for missed entities. Duplicate "
        "entity mentions across chunks are reconciled via exact string matching and summarized into a "
        "single canonical description, while duplicate relationships are aggregated into weighted edges "
        "whose weight equals the occurrence count.\n\n"
        "## Hierarchical Leiden Community Detection\n"
        "Once the weighted knowledge graph is constructed, Microsoft Research applies the Leiden "
        "algorithm via the graspologic library to recursively partition the graph into nested modular "
        "communities. Unlike the older Louvain algorithm, Leiden guarantees well-connected communities. "
        "Recursive partitioning creates levels C0 through C3, where C0 represents coarse root-level "
        "communities and C3 represents fine-grained leaf communities. Each level forms a mutually "
        "exclusive, collectively exhaustive partition of all graph nodes.\n\n"
        "## Bottom-Up Summarization and Map-Reduce Querying\n"
        "GraphRAG generates report-like community summaries bottom-up within a fixed 8k-token context "
        "window. For leaf communities, edges are prioritized by combined source and target node degree "
        "so the most prominent entities fit inside the context budget. Higher-level communities "
        "recursively substitute shorter sub-community summaries when raw element descriptions exceed "
        "8k tokens. At query time, GraphRAG shuffles community summaries, runs parallel map calls to "
        "generate scored partial answers (0 to 100), filters out zero-score responses, and reduces the "
        "highest-scoring partial answers into a final global response.\n\n"
        "## Retrieval Baselines and Vector Search\n"
        "In the evaluation, GraphRAG levels C0 through C3 were benchmarked against two baselines: "
        "Vector RAG semantic search (SS) and direct map-reduce source text summarization (TS). "
        "Production Vector RAG pipelines typically encode text chunks with dense embeddings and index "
        "them using FAISS for fast approximate nearest-neighbor search, whereas smaller datasets can "
        "use exact cosine similarity in NumPy. Although TS matches GraphRAG in comprehensiveness, "
        "root-level C0 community summaries require over 97 percent fewer context tokens per query.\n\n"
        "## Datasets and Evaluation with LLM-as-a-Judge and Claimify\n"
        "Darren Edge and his team evaluated GraphRAG on two real-world corpora in the one-million-token "
        "range: Behind the Tech podcast transcripts hosted by Microsoft CTO Kevin Scott (1,669 chunks, "
        "8,564 nodes, 20,691 edges) and MultiHop-RAG news articles (3,197 chunks, 15,754 nodes, 19,520 "
        "edges). Because global sensemaking questions have no single ground-truth answer, the team "
        "used LLM-as-a-Judge head-to-head comparisons across Comprehensiveness, Diversity, Empowerment, "
        "and a Directness control criterion, validated with Wilcoxon signed-rank tests. GraphRAG achieved "
        "72 to 83 percent comprehensiveness win rates and 62 to 82 percent diversity win rates over "
        "Vector RAG. In Experiment 2, the authors validated these results using Claimify to extract "
        "47,075 atomic factual claims and Scikit-learn agglomerative clustering with 1 minus ROUGE-L "
        "distance, confirming 78 percent alignment with LLM-as-a-Judge comprehensiveness winners."
    )

    chunks = chunker.chunk_text_hierarchical(sample_doc, doc_title="GraphRAG Paper")
    effective_ctx = max(OLLAMA_NUM_CTX, MAX_CONTEXT_TOKENS)
    print(
        f"Using Ollama native chat: {OLLAMA_MODEL} | num_ctx={effective_ctx} "
        f"| chunks={len(chunks)} | max_gleanings={MAX_GLEANINGS} "
        f"| confidence_threshold={CONFIDENCE_THRESHOLD}"
    )
    client = build_ollama_client()

    per_chunk_extractions: list[ChunkExtraction] = []
    all_stats: list[dict] = []
    total_dropped_e = 0
    total_dropped_r = 0
    total_entities = 0
    total_rels = 0

    total_start = time.perf_counter()
    for i, chunk in enumerate(chunks, start=1):
        t0 = time.perf_counter()
        result, stats = extract_and_glean_chunk(chunk, client=client)
        per_chunk_extractions.append(result)
        total_entities += len(result.entities)
        total_rels += len(result.relationships)
        total_dropped_e += stats["dropped_low_conf_entities"]
        total_dropped_r += stats["dropped_low_conf_rels"]
        all_stats.append({"chunk": i, **stats})

        gate_summary = ", ".join(
            f"r{g['round']}={'YES' if g['should_glean'] else 'NO'}"
            + (f"(P_yes={g['p_yes']:.2f})" if g["p_yes"] is not None else "")
            for g in stats["glean_checks"]
        ) or "skipped"
        print(
            f"[Chunk {i}/{len(chunks)}] {time.perf_counter() - t0:.2f}s | "
            f"{len(result.entities)} entities, {len(result.relationships)} rels | "
            f"gate=[{gate_summary}] | "
            f"gleaned=+{stats['gleaned_entities']}e/+{stats['gleaned_rels']}r | "
            f"dropped_low_conf={stats['dropped_low_conf_entities']}e/{stats['dropped_low_conf_rels']}r"
        )

    out_path = save_extraction(
        per_chunk_extractions,
        OUTPUT_DIR / "extractions.json",
        source_text=sample_doc,
        chunks=chunks,
        glean_stats=all_stats,
    )
    print(
        f"\nSaved {len(per_chunk_extractions)} chunk extractions "
        f"({total_entities} raw entity mentions, {total_rels} raw relationships; "
        f"dropped {total_dropped_e}e/{total_dropped_r}r below {CONFIDENCE_THRESHOLD}) "
        f"to {out_path} in {time.perf_counter() - total_start:.2f}s"
    )
