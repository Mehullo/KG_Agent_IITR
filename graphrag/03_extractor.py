"""
Phase 2 — Entity & Relationship Extractor with In-Chat Logit-Gated Gleaning

Supports two interchangeable backends:
  1. `ollama` (local RTX 4050, default): native `ollama.Client.chat(...)` keeping
     every chunk in a single KV-cached multi-turn chat session.
  2. `vllm` (remote DGX 96 GB): OpenAI-compatible `ChatOpenAI` pointing to
     `VLLM_BASE_URL` (default `http://localhost:8001/v1`) with batched async
     concurrency (`asyncio.Semaphore`) and model-specific `extra_body` presets.

Strict Per-Model Output Isolation:
  All checkpoints, metrics, and pilot reports are routed to:
      output/<model_slug>/<dataset>/extractions.jsonl
      output/<model_slug>/<dataset>/run_metrics.json
      output/<model_slug>/<dataset>/pilot_report.json   (when sample_fraction < 1.0 or --pilot)

Gleaning flow (Edge et al., 2025, Sec. 3.1.2 & Appendix A.2):
  1. Turn 1: Extract entities & relationships (with per-entity/rel `confidence` in [0, 1]).
  2. Turn 2: Ask whether any entities/relationships were missed (`YES`/`NO`),
             reading first-token `logprobs` to compute P(YES) vs P(NO).
  3. Turn 3 (only if YES): In the SAME chat (KV-cache hit), ask for the missed
             items with confidence scores and merge unique additions.
  4. Filter: Drop any entity/relationship whose `confidence < CONFIDENCE_THRESHOLD`
             (and any relationship referencing a dropped entity).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import ollama
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "10240"))

VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "http://localhost:8001/v1").rstrip("/")
VLLM_API_KEY = os.getenv("VLLM_API_KEY", "EMPTY")
MAX_CONCURRENCY = int(os.getenv("MAX_CONCURRENCY", "16"))

MAX_CONTEXT_TOKENS = int(os.getenv("MAX_CONTEXT_TOKENS", "8000"))
MAX_GLEANINGS = int(os.getenv("MAX_GLEANINGS", "1"))
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.4"))
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"

# 3-Model DGX Benchmarking Presets (short slug -> Hugging Face model id + extra_body)
MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "llama-3.3-70b": {
        "model_id": "nvidia/Llama-3.3-70B-Instruct-NVFP4",
        "extra_body": {},
        "description": "Standard dense Transformer (4-bit NVFP4, native Blackwell B200), no thinking params.",
    },
    "gpt-oss-120b": {
        "model_id": "openai/gpt-oss-120b",
        "extra_body": {"reasoning_effort": "low"},
        "description": "MoE MXFP4 with low reasoning effort.",
    },
    "qwen-3.8-27b": {
        "model_id": "Qwen/Qwen3.8-27B-FP8",
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        "description": "Compact dense hybrid-attention (FP8) with thinking disabled.",
    },
}

# --- Gemini config (commented out while running locally / on DGX vLLM) ---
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
   - name: Name of the entity, capitalized (UPPERCASE for consistent deduplication). ALWAYS preserve normal spaces between words (e.g., "KEVIN SCOTT", NEVER "KEVINSCOTT"; "ARTIFICIAL INTELLIGENCE", NEVER "ARTIFICIALINTELLIGENCE"). Do NOT extract pronouns ("I", "ME", "WE", "YOU", "HE", "SHE", "THEY"), bare years ("2017"), or ungrounded generic nouns ("BOOK").
   - entity_type: One of the following types: [{entity_types}] (use WORK for books/podcasts/papers/movies/articles, PRODUCT for named apps/services distinct from underlying TECHNOLOGY, and METRIC for named benchmarks/scores; do NOT invent new types).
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
    "Do NOT repeat items you already extracted. Reuse exact canonical UPPERCASE names with normal "
    "spaces preserved (e.g., 'KEVIN SCOTT', NEVER 'KEVINSCOTT'). Do NOT extract pronouns ('I', 'WE', "
    "'YOU'), bare years ('2017'), or generic nouns. For every missed entity, include a `confidence` "
    "float (0.0-1.0). For every missed relationship, include a `strength` integer (1-10) and a "
    "`confidence` float (0.0-1.0) reflecting how clearly the text supports the relationship. "
    "Return strictly valid JSON matching the requested schema."
)

DEFAULT_ENTITY_TYPES = [
    "ORGANIZATION",
    "PERSON",
    "TECHNOLOGY",
    "PRODUCT",
    "WORK",
    "CONCEPT",
    "LOCATION",
    "EVENT",
    "METRIC",
]


# ---------------------------------------------------------------------------
# PART A: Pydantic Schemas (100% Intact)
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
# PART B: Shared Helpers (Filtering, Merging, Slug & Checkpoint Management)
# ---------------------------------------------------------------------------
def sanitize_slug(value: str) -> str:
    """Convert any model name or dataset name into a safe directory slug."""
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", value.strip())
    return cleaned.strip("_").lower() or "default"


def resolve_run_output_dir(
    model_slug: str,
    dataset_name: str,
    base_output_dir: Path = OUTPUT_DIR,
) -> Path:
    """Return isolated per-model, per-dataset directory: `output/<model_slug>/<dataset>/`."""
    run_dir = base_output_dir / sanitize_slug(model_slug) / sanitize_slug(dataset_name)
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def resolve_model_config(
    backend: str,
    model_preset: str | None = None,
    model_override: str | None = None,
) -> tuple[str, str, str, dict[str, Any]]:
    """
    Resolve `(backend, model_slug, model_id, extra_body)`.
    Passing `--model-preset` automatically activates the `vllm` preset config.
    """
    if model_preset is not None:
        if model_preset not in MODEL_PRESETS:
            raise ValueError(
                f"Unknown model preset '{model_preset}'. Valid presets: {list(MODEL_PRESETS)}"
            )
        preset = MODEL_PRESETS[model_preset]
        return (
            backend,
            model_preset,
            model_override or preset["model_id"],
            dict(preset["extra_body"]),
        )

    if backend == "vllm":
        model_id = model_override or os.getenv(
            "VLLM_MODEL", MODEL_PRESETS["llama-3.3-70b"]["model_id"]
        )
        slug = sanitize_slug(model_id.split("/")[-1])
        return backend, slug, model_id, {}

    model_id = model_override or OLLAMA_MODEL
    slug = sanitize_slug(model_id.replace(":", "-"))
    return backend, slug, model_id, {}


def _strip_json_fences(raw: str) -> str:
    """Remove accidental markdown ```json fences before Pydantic JSON parsing."""
    text = (raw or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _decision_from_yes_no_probs(
    candidates: list[tuple[str, float]],
    raw_text: str,
) -> tuple[bool, float | None, float | None, str]:
    """Compute normalized P(YES) vs P(NO) from `(token, logprob)` candidates."""
    yes_prob = 0.0
    no_prob = 0.0
    for tok, lp in candidates:
        upper = (tok or "").strip().upper()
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
    return raw_text.upper().startswith("YES"), None, None, raw_text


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


def _load_completed_chunk_ids(jsonl_path: Path) -> tuple[set[str], list[dict]]:
    """Load existing checkpoint records from append-only JSONL for automatic resume."""
    if not jsonl_path.exists():
        return set(), []
    records: list[dict] = []
    done_ids: set[str] = set()
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        records.append(obj)
        cid = obj.get("chunk_id")
        if cid:
            done_ids.add(str(cid))
    return done_ids, records


def _normalize_surface_key(name: str) -> str:
    """Exact lossless surface key (strip + upper + collapse spaces)."""
    return " ".join(name.strip().upper().split())


def _canonical_drift_key(name: str) -> str:
    """Aggressive alphanumeric key used ONLY to count duplicate-name drift (e.g. 'GRAPH RAG' vs 'GRAPHRAG')."""
    return re.sub(r"[^A-Z0-9]+", "", name.strip().upper())


def compute_run_metrics(
    records: list[dict],
    *,
    model_slug: str,
    model_id: str,
    dataset: str,
    backend: str,
    total_wall_s: float,
    sample_fraction: float,
    seed: int,
    max_concurrency: int,
    confidence_threshold: float,
    max_gleanings: int,
    resumed_chunks: int = 0,
) -> dict[str, Any]:
    """Compute structured run / pilot evaluation metrics from JSONL checkpoint records."""
    total_chunks = len(records)
    valid_records = [r for r in records if r.get("schema_valid", False)]
    schema_valid_chunks = len(valid_records)
    schema_validity_pct = (
        round(100.0 * schema_valid_chunks / total_chunks, 2) if total_chunks else 0.0
    )

    latencies = [float(r["latency_s"]) for r in records if r.get("latency_s") is not None]
    avg_latency_s = round(sum(latencies) / len(latencies), 4) if latencies else 0.0
    sum_latency_s = sum(latencies)
    effective_wall_s = max(total_wall_s, 1e-6) if total_wall_s > 0 else max(sum_latency_s, 1e-6)
    throughput = round(total_chunks / effective_wall_s, 4) if total_chunks else 0.0

    pass1_e = 0
    pass1_r = 0
    gleaned_e = 0
    gleaned_r = 0
    dropped_e = 0
    dropped_r = 0
    raw_final_e = 0
    raw_final_r = 0

    unique_entities: set[str] = set()
    unique_edges: set[tuple[str, str]] = set()
    drift_clusters: dict[str, set[str]] = defaultdict(set)

    for rec in valid_records:
        gs = rec.get("glean_stats") or {}
        pass1_e += int(gs.get("pass1_entities", 0))
        pass1_r += int(gs.get("pass1_rels", 0))
        gleaned_e += int(gs.get("gleaned_entities", 0))
        gleaned_r += int(gs.get("gleaned_rels", 0))
        dropped_e += int(gs.get("dropped_low_conf_entities", 0))
        dropped_r += int(gs.get("dropped_low_conf_rels", 0))

        ext = rec.get("extraction") or {}
        for ent in ext.get("entities") or []:
            raw_final_e += 1
            norm = _normalize_surface_key(str(ent.get("name", "")))
            if norm:
                unique_entities.add(norm)
                drift_key = _canonical_drift_key(norm)
                if drift_key:
                    drift_clusters[drift_key].add(norm)

        for rel in ext.get("relationships") or []:
            raw_final_r += 1
            src = _normalize_surface_key(str(rel.get("source", "")))
            tgt = _normalize_surface_key(str(rel.get("target", "")))
            if src and tgt and src != tgt:
                edge = (src, tgt) if src < tgt else (tgt, src)
                unique_edges.add(edge)

    duplicate_name_drift_count = sum(
        len(variants) - 1 for variants in drift_clusters.values() if len(variants) > 1
    )
    drift_rate_pct = (
        round(100.0 * duplicate_name_drift_count / len(unique_entities), 2)
        if unique_entities
        else 0.0
    )

    glean_entity_lift_pct = round(100.0 * gleaned_e / pass1_e, 2) if pass1_e else 0.0
    glean_rel_lift_pct = round(100.0 * gleaned_r / pass1_r, 2) if pass1_r else 0.0

    return {
        "model_slug": model_slug,
        "model_id": model_id,
        "dataset": dataset,
        "backend": backend,
        "sample_fraction": sample_fraction,
        "seed": seed,
        "max_concurrency": max_concurrency,
        "confidence_threshold": confidence_threshold,
        "max_gleanings": max_gleanings,
        "total_chunks": total_chunks,
        "resumed_chunks": resumed_chunks,
        "schema_valid_chunks": schema_valid_chunks,
        "schema_validity_pct": schema_validity_pct,
        "avg_latency_s": avg_latency_s,
        "total_runtime_s": round(total_wall_s, 3),
        "sum_chunk_latency_s": round(sum_latency_s, 3),
        "throughput_chunks_per_sec": throughput,
        "pass1_entities": pass1_e,
        "pass1_rels": pass1_r,
        "gleaned_entities": gleaned_e,
        "gleaned_rels": gleaned_r,
        "gleaning_entity_lift_pct": glean_entity_lift_pct,
        "gleaning_rel_lift_pct": glean_rel_lift_pct,
        "dropped_low_conf_entities": dropped_e,
        "dropped_low_conf_rels": dropped_r,
        "final_raw_entities": raw_final_e,
        "final_raw_edges": raw_final_r,
        "unique_entities": len(unique_entities),
        "unique_edges": len(unique_edges),
        "duplicate_name_drift_count": duplicate_name_drift_count,
        "duplicate_name_drift_rate_pct": drift_rate_pct,
        "drift_examples": sorted(
            [sorted(vs) for vs in drift_clusters.values() if len(vs) > 1],
            key=len,
            reverse=True,
        )[:10],
    }


def format_pilot_report(metrics: dict[str, Any]) -> str:
    """Format a concise CLI evaluation report from `run_metrics.json`."""
    lines = [
        "",
        "=" * 68,
        f"EVALUATION REPORT | model={metrics['model_slug']} | dataset={metrics['dataset']}",
        "=" * 68,
        f"Backend / Model ID       : {metrics['backend']} / {metrics['model_id']}",
        f"Chunks Processed         : {metrics['total_chunks']} (resumed={metrics['resumed_chunks']}, sample_fraction={metrics['sample_fraction']}, seed={metrics['seed']})",
        f"Schema Validity          : {metrics['schema_valid_chunks']}/{metrics['total_chunks']} ({metrics['schema_validity_pct']:.2f}%)",
        f"Avg Latency / Chunk      : {metrics['avg_latency_s']:.3f}s | Wall Runtime: {metrics['total_runtime_s']:.2f}s",
        f"Throughput               : {metrics['throughput_chunks_per_sec']:.3f} chunks/sec (concurrency={metrics['max_concurrency']})",
        f"Pass 1 -> Gleaned        : Entities {metrics['pass1_entities']} -> +{metrics['gleaned_entities']} ({metrics['gleaning_entity_lift_pct']:+.2f}%) | Edges {metrics['pass1_rels']} -> +{metrics['gleaned_rels']} ({metrics['gleaning_rel_lift_pct']:+.2f}%)",
        f"Post-Glean Filter Drop   : {metrics['dropped_low_conf_entities']} entities / {metrics['dropped_low_conf_rels']} edges (< {metrics['confidence_threshold']})",
        f"Unique Entities / Edges  : {metrics['unique_entities']} / {metrics['unique_edges']}",
        f"Duplicate-Name Drift     : {metrics['duplicate_name_drift_count']} ({metrics['duplicate_name_drift_rate_pct']:.2f}%)",
    ]
    if metrics.get("drift_examples"):
        preview = "; ".join(" ~ ".join(grp) for grp in metrics["drift_examples"][:5])
        lines.append(f"Drift Examples           : {preview}")
    lines.append("=" * 68)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# PART C: Ollama Backend (Native KV-Cached Multi-Turn Chat & Logit Gate)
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

    candidates: list[tuple[str, float]] = []
    token_logprobs = getattr(response, "logprobs", None) or []
    if token_logprobs:
        first_pos = token_logprobs[0]
        raw_cands = getattr(first_pos, "top_logprobs", None) or [first_pos]
        for cand in raw_cands:
            tok = getattr(cand, "token", "") or ""
            lp = getattr(cand, "logprob", None)
            if lp is not None:
                candidates.append((tok, float(lp)))

    return _decision_from_yes_no_probs(candidates, raw_text)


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
    on a single chunk via Ollama, reusing `messages` for KV-cache hits.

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
    raw_json = _strip_json_fences(resp.message.content or "{}")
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
        glean_json = _strip_json_fences(glean_resp.message.content or "{}")
        messages.append({"role": "assistant", "content": glean_json})
        missed = ChunkExtraction.model_validate_json(glean_json)

        merged, new_e, new_r = _merge_chunk_additions(merged, missed)
        stats["gleaned_entities"] += new_e
        stats["gleaned_rels"] += new_r
        if new_e == 0 and new_r == 0:
            break

    # Post-gleaning confidence filter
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
    model: str = OLLAMA_MODEL,
) -> Path:
    """
    Persist per-chunk extraction results (preserving cross-chunk duplicates so
    04_graph_builder.py can aggregate descriptions and count edge occurrences).
    """
    filepath.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model,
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
# PART D: OpenAI-Compatible vLLM Backend (Lazy-Imported `ChatOpenAI`)
# ---------------------------------------------------------------------------
def build_vllm_chat_model(
    model_id: str,
    *,
    base_url: str = VLLM_BASE_URL,
    api_key: str = VLLM_API_KEY,
    extra_body: dict[str, Any] | None = None,
    temperature: float = 0.0,
    timeout: float = 180.0,
    max_retries: int = 3,
):
    """Build a `langchain_openai.ChatOpenAI` client targeting the local DGX vLLM server."""
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:
        raise ImportError(
            "vLLM backend requires `langchain-openai` (and `openai`). "
            "Install inside your DGX venv: `pip install langchain-openai openai`"
        ) from exc

    kwargs: dict[str, Any] = {
        "model": model_id,
        "base_url": base_url,
        "api_key": api_key,
        "temperature": temperature,
        "timeout": timeout,
        "max_retries": max_retries,
    }
    if extra_body:
        kwargs["extra_body"] = extra_body
    return ChatOpenAI(**kwargs)


async def _vllm_ainvoke_with_retry(
    chat_model: Any,
    messages: list[dict[str, str]],
    *,
    bind_kwargs: dict[str, Any] | None = None,
    max_attempts: int = 3,
):
    """Invoke `ChatOpenAI.ainvoke` with exponential backoff + jitter."""
    runnable = chat_model.bind(**bind_kwargs) if bind_kwargs else chat_model
    last_err: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return await runnable.ainvoke(messages)
        except Exception as exc:
            last_err = exc
            if attempt == max_attempts:
                break
            sleep_s = (0.5 * (2 ** (attempt - 1))) + random.uniform(0.0, 0.25)
            await asyncio.sleep(sleep_s)
    raise RuntimeError(f"vLLM call failed after {max_attempts} attempts: {last_err}") from last_err


async def _vllm_check_missed_with_logprobs(
    chat_model: Any,
    messages: list[dict[str, str]],
    *,
    extra_body: dict[str, Any] | None = None,
) -> tuple[bool, float | None, float | None, str]:
    """Same-chat YES/NO logit gate for OpenAI-compatible vLLM responses."""
    messages.append({"role": "user", "content": GLEAN_CHECK_PROMPT})
    bind_kwargs: dict[str, Any] = {
        "max_tokens": 1,
        "logprobs": True,
        "top_logprobs": 10,
    }
    if extra_body:
        bind_kwargs["extra_body"] = extra_body
    response = await _vllm_ainvoke_with_retry(chat_model, messages, bind_kwargs=bind_kwargs)
    raw_text = str(response.content or "").strip()
    messages.append({"role": "assistant", "content": raw_text or "NO"})

    candidates: list[tuple[str, float]] = []
    meta = getattr(response, "response_metadata", None) or {}
    lp_block = meta.get("logprobs") or {}
    content_lps = lp_block.get("content") or []
    if content_lps:
        first_pos = content_lps[0]
        raw_cands = first_pos.get("top_logprobs") or [first_pos]
        for cand in raw_cands:
            tok = cand.get("token", "") if isinstance(cand, dict) else getattr(cand, "token", "")
            lp = cand.get("logprob") if isinstance(cand, dict) else getattr(cand, "logprob", None)
            if lp is not None:
                candidates.append((str(tok), float(lp)))

    return _decision_from_yes_no_probs(candidates, raw_text)


async def extract_and_glean_chunk_vllm(
    text: str,
    chat_model: Any,
    *,
    entity_types: list[str] | None = None,
    extra_body: dict[str, Any] | None = None,
    max_gleanings: int = MAX_GLEANINGS,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
) -> tuple[ChunkExtraction, dict]:
    """
    Async Pass 1 extraction + in-chat logit-gated gleaning loop against vLLM.
    Uses vLLM guided JSON decoding matching `ChunkExtraction.model_json_schema()`.
    """
    schema = ChunkExtraction.model_json_schema()
    json_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "ChunkExtraction",
            "schema": schema,
            "strict": False,
        },
    }
    bind_extract: dict[str, Any] = {"response_format": json_format}
    if extra_body:
        bind_extract["extra_body"] = extra_body

    types_str = ", ".join(entity_types or DEFAULT_ENTITY_TYPES)
    prompt = EXTRACTION_PROMPT.format(entity_types=types_str, input_text=text)

    # Turn 1: Initial extraction
    messages: list[dict[str, str]] = [{"role": "user", "content": prompt}]
    resp = await _vllm_ainvoke_with_retry(chat_model, messages, bind_kwargs=bind_extract)
    raw_json = _strip_json_fences(str(resp.content or "{}"))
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
        should_glean, p_yes, p_no, raw_vote = await _vllm_check_missed_with_logprobs(
            chat_model, messages, extra_body=extra_body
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
        glean_resp = await _vllm_ainvoke_with_retry(chat_model, messages, bind_kwargs=bind_extract)
        glean_json = _strip_json_fences(str(glean_resp.content or "{}"))
        messages.append({"role": "assistant", "content": glean_json})
        missed = ChunkExtraction.model_validate_json(glean_json)

        merged, new_e, new_r = _merge_chunk_additions(merged, missed)
        stats["gleaned_entities"] += new_e
        stats["gleaned_rels"] += new_r
        if new_e == 0 and new_r == 0:
            break

    # Post-gleaning confidence filter
    merged, dropped_e, dropped_r = filter_extraction_by_confidence(
        merged, threshold=confidence_threshold
    )
    stats["dropped_low_conf_entities"] = dropped_e
    stats["dropped_low_conf_rels"] = dropped_r

    return merged, stats


# ---------------------------------------------------------------------------
# PART E: Chunk Loading, Deterministic Sampling & Async Checkpoint Runner
# ---------------------------------------------------------------------------
def _load_chunker():
    """Import sibling script `01_chunker.py` despite leading digits."""
    if "chunker_01" in sys.modules:
        return sys.modules["chunker_01"]
    chunker_path = Path(__file__).resolve().parent / "01_chunker.py"
    spec = importlib.util.spec_from_file_location("chunker_01", chunker_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {chunker_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["chunker_01"] = module
    spec.loader.exec_module(module)
    return module


def load_and_chunk_corpus(input_path: Path, chunker: Any) -> list[dict[str, Any]]:
    """Load normalized JSONL docs from `00_dataset_loader.py` and split into chunks."""
    items: list[dict[str, Any]] = []
    for line_idx, line in enumerate(input_path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        doc = json.loads(line)
        doc_id = str(doc.get("doc_id") or f"doc_{line_idx:05d}")
        title = str(doc.get("title") or doc_id)
        text = str(doc.get("text") or "").strip()
        if not text:
            continue
        chunks = chunker.chunk_text_hierarchical(text, doc_title=title)
        for c_idx, chunk_str in enumerate(chunks):
            chunk_id = f"{doc_id}__c{c_idx:04d}"
            items.append(
                {
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "title": title,
                    "chunk_index": c_idx,
                    "text": chunk_str,
                }
            )
    return items


def deterministic_sample_chunks(
    chunks: list[dict[str, Any]],
    sample_fraction: float,
    seed: int,
    max_chunks: int | None = None,
) -> list[dict[str, Any]]:
    """Select an identical seeded slice of chunks across all models."""
    if not (0.0 < sample_fraction <= 1.0):
        raise ValueError(f"sample_fraction must be in (0.0, 1.0], got {sample_fraction}")
    ordered = sorted(chunks, key=lambda c: c["chunk_id"])
    if sample_fraction < 1.0:
        k = max(1, int(round(len(ordered) * sample_fraction)))
        rng = random.Random(seed)
        chosen = set(rng.sample(range(len(ordered)), min(k, len(ordered))))
        ordered = [item for idx, item in enumerate(ordered) if idx in chosen]
    if max_chunks is not None:
        ordered = ordered[:max_chunks]
    return ordered


async def run_batch_extraction(
    chunk_items: list[dict[str, Any]],
    *,
    backend: str,
    model_slug: str,
    model_id: str,
    extra_body: dict[str, Any],
    dataset: str,
    max_concurrency: int,
    max_gleanings: int,
    confidence_threshold: float,
    sample_fraction: float,
    seed: int,
    is_pilot: bool,
    output_root: Path = OUTPUT_DIR,
) -> tuple[Path, dict[str, Any]]:
    """
    Execute batched extraction with append-only JSONL checkpointing inside the
    strictly isolated `output/<model_slug>/<dataset>/` directory.
    """
    run_dir = resolve_run_output_dir(model_slug, dataset, base_output_dir=output_root)
    jsonl_path = run_dir / "extractions.jsonl"
    metrics_path = run_dir / "run_metrics.json"
    pilot_path = run_dir / "pilot_report.json"

    done_ids, existing_records = _load_completed_chunk_ids(jsonl_path)
    pending = [item for item in chunk_items if item["chunk_id"] not in done_ids]

    print(
        f"Run Dir      : {run_dir}\n"
        f"Backend      : {backend} | slug={model_slug} | model={model_id}\n"
        f"Extra Body   : {extra_body or '{}'}\n"
        f"Chunks       : total={len(chunk_items)} | already_done={len(done_ids)} | pending={len(pending)}\n"
        f"Settings     : concurrency={max_concurrency} | max_gleanings={max_gleanings} "
        f"| conf_thresh={confidence_threshold} | sample_fraction={sample_fraction} | seed={seed}"
    )

    write_lock = asyncio.Lock()
    sem = asyncio.Semaphore(max(1, max_concurrency))
    new_records: list[dict] = []

    ollama_client = build_ollama_client() if backend == "ollama" else None
    vllm_chat = (
        build_vllm_chat_model(model_id, extra_body=extra_body) if backend == "vllm" else None
    )

    t_start = time.perf_counter()

    async def _process_one(idx: int, item: dict[str, Any]) -> None:
        async with sem:
            t0 = time.perf_counter()
            record: dict[str, Any] = {
                "chunk_id": item["chunk_id"],
                "doc_id": item["doc_id"],
                "chunk_index": item["chunk_index"],
                "text": item["text"],
                "model": model_id,
                "model_slug": model_slug,
                "dataset": dataset,
                "backend": backend,
                "schema_valid": False,
                "error": None,
                "latency_s": None,
                "glean_stats": {},
                "extraction": None,
            }
            try:
                if backend == "vllm":
                    extraction, stats = await extract_and_glean_chunk_vllm(
                        item["text"],
                        vllm_chat,
                        extra_body=extra_body,
                        max_gleanings=max_gleanings,
                        confidence_threshold=confidence_threshold,
                    )
                else:
                    extraction, stats = await asyncio.to_thread(
                        extract_and_glean_chunk,
                        item["text"],
                        client=ollama_client,
                        model=model_id,
                        max_gleanings=max_gleanings,
                        confidence_threshold=confidence_threshold,
                    )
                record["schema_valid"] = True
                record["glean_stats"] = stats
                record["extraction"] = extraction.model_dump()
            except Exception as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                record["latency_s"] = round(time.perf_counter() - t0, 4)

            async with write_lock:
                with jsonl_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                new_records.append(record)
                if record["schema_valid"]:
                    gs = record["glean_stats"]
                    ext_d = record["extraction"]
                    gate_summary = ", ".join(
                        f"r{g['round']}={'YES' if g['should_glean'] else 'NO'}"
                        + (f"(P_yes={g['p_yes']:.2f})" if g["p_yes"] is not None else "")
                        for g in gs.get("glean_checks", [])
                    ) or "skipped"
                    print(
                        f"[{idx}/{len(pending)}] {item['chunk_id']} | {record['latency_s']:.2f}s | "
                        f"{len(ext_d['entities'])}e/{len(ext_d['relationships'])}r | "
                        f"gate=[{gate_summary}] | "
                        f"gleaned=+{gs['gleaned_entities']}e/+{gs['gleaned_rels']}r | "
                        f"drop={gs['dropped_low_conf_entities']}e/{gs['dropped_low_conf_rels']}r"
                    )
                else:
                    print(
                        f"[{idx}/{len(pending)}] {item['chunk_id']} | {record['latency_s']:.2f}s | "
                        f"FAILED: {record['error']}"
                    )

    if pending:
        # For Ollama local runs keep sequential execution unless user explicitly increases concurrency.
        if backend == "ollama" and max_concurrency <= 1:
            for idx, item in enumerate(pending, start=1):
                await _process_one(idx, item)
        else:
            await asyncio.gather(
                *[_process_one(idx, item) for idx, item in enumerate(pending, start=1)]
            )

    total_wall_s = time.perf_counter() - t_start
    all_records = existing_records + new_records
    metrics = compute_run_metrics(
        all_records,
        model_slug=model_slug,
        model_id=model_id,
        dataset=dataset,
        backend=backend,
        total_wall_s=total_wall_s,
        sample_fraction=sample_fraction,
        seed=seed,
        max_concurrency=max_concurrency,
        confidence_threshold=confidence_threshold,
        max_gleanings=max_gleanings,
        resumed_chunks=len(done_ids),
    )

    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if is_pilot or sample_fraction < 1.0:
        pilot_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(format_pilot_report(metrics))
    print(f"Checkpoint JSONL : {jsonl_path}")
    print(f"Run Metrics JSON : {metrics_path}")
    if is_pilot or sample_fraction < 1.0:
        print(f"Pilot Report JSON: {pilot_path}")

    return run_dir, metrics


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


SAMPLE_DOC = (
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GraphRAG Entity/Relationship Extractor with Ollama & 3-Model vLLM support."
    )
    parser.add_argument(
        "--backend",
        choices=["ollama", "vllm"],
        default=None,
        help="Inference backend (default: vllm when --model-preset is set, else ollama).",
    )
    parser.add_argument(
        "--model-preset",
        choices=list(MODEL_PRESETS.keys()),
        default=None,
        help="Preset DGX model slug routing outputs to output/<model_preset>/<dataset>/.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional explicit model name/ID overriding the backend or preset default.",
    )
    parser.add_argument(
        "--dataset",
        default="sample",
        help="Dataset slug for isolated output folder (e.g. podcasts, multihop_rag, sample).",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to normalized JSONL corpus from 00_dataset_loader.py (default: built-in sample doc).",
    )
    parser.add_argument(
        "--sample-fraction",
        type=float,
        default=None,
        help="Deterministic chunk sample fraction in (0.0, 1.0] (default: 0.05 with --pilot, else 1.0).",
    )
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Enable pilot mode (defaults to --sample-fraction 0.05 and saves pilot_report.json).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Fixed random seed for deterministic chunk slicing across all models.",
    )
    parser.add_argument(
        "--max-chunks",
        type=int,
        default=None,
        help="Optional hard cap on number of chunks to process (useful for 3-chunk dry runs).",
    )
    parser.add_argument(
        "--max-concurrency",
        "--batch-size",
        dest="max_concurrency",
        type=int,
        default=None,
        help=f"Max concurrent async calls / batch size (default: {MAX_CONCURRENCY} for vLLM, 1 for Ollama).",
    )
    parser.add_argument(
        "--max-gleanings",
        type=int,
        default=MAX_GLEANINGS,
        help="Max in-chat logit-gated gleaning rounds per chunk.",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=CONFIDENCE_THRESHOLD,
        help="Post-gleaning confidence cutoff for entities and relationships.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    backend = args.backend or ("vllm" if args.model_preset else "ollama")
    backend, model_slug, model_id, extra_body = resolve_model_config(
        backend=backend,
        model_preset=args.model_preset,
        model_override=args.model,
    )

    sample_fraction = (
        args.sample_fraction
        if args.sample_fraction is not None
        else (0.05 if args.pilot else 1.0)
    )
    max_concurrency = (
        args.max_concurrency
        if args.max_concurrency is not None
        else (MAX_CONCURRENCY if backend == "vllm" else 1)
    )

    chunker = _load_chunker()
    if args.input is not None:
        raw_chunks = load_and_chunk_corpus(args.input, chunker)
    else:
        doc_chunks = chunker.chunk_text_hierarchical(SAMPLE_DOC, doc_title="GraphRAG Paper")
        doc_hash = hashlib.sha1(SAMPLE_DOC.encode("utf-8")).hexdigest()[:8]
        raw_chunks = [
            {
                "chunk_id": f"sample_{doc_hash}__c{idx:04d}",
                "doc_id": f"sample_{doc_hash}",
                "title": "GraphRAG Paper",
                "chunk_index": idx,
                "text": text,
            }
            for idx, text in enumerate(doc_chunks)
        ]

    selected_chunks = deterministic_sample_chunks(
        raw_chunks,
        sample_fraction=sample_fraction,
        seed=args.seed,
        max_chunks=args.max_chunks,
    )

    asyncio.run(
        run_batch_extraction(
            selected_chunks,
            backend=backend,
            model_slug=model_slug,
            model_id=model_id,
            extra_body=extra_body,
            dataset=args.dataset,
            max_concurrency=max_concurrency,
            max_gleanings=args.max_gleanings,
            confidence_threshold=args.confidence_threshold,
            sample_fraction=sample_fraction,
            seed=args.seed,
            is_pilot=args.pilot,
        )
    )


if __name__ == "__main__":
    main()
