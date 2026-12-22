"""
Phase 2 — Dual-Chunk Gleaning Pass (Edge et al., 2025, Sec. 3.1.2)
Reads saved initial extractions from `output/extractions.json`, chunks the
source text into coarser 2400-token windows (200 overlap) via `01_chunker.py`,
asks the LLM for any missed entities/relationships, and writes the updated
result to `output/extractions_gleaned.json` (leaving the original untouched for diffing).
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

MAX_GLEANINGS = int(os.getenv("MAX_GLEANINGS", "1"))
_REPO_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = _REPO_DIR.parent / "output"
INPUT_FILE = OUTPUT_DIR / "extractions.json"
OUTPUT_FILE = OUTPUT_DIR / "extractions_gleaned.json"


def _load_module(module_name: str, filename: str):
    """Import sibling scripts whose filenames begin with digits."""
    path = _REPO_DIR / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


GLEAN_PROMPT = """
-Goal-
MANY entities and relationships were missed in the initial extraction pass.
Review the larger text window below along with what was already extracted, and
return ONLY the *missed* entities and relationships. Do NOT repeat items that
are already listed.

-Rules-
1. Entity names MUST be UPPERCASE and match exact names if referencing an existing entity.
2. Entity types must come from: [{entity_types}].
3. Return strictly valid JSON matching the requested schema. If nothing was missed,
   return empty lists for entities and relationships.

-Already Extracted Entities-
{existing_entities}

-Already Extracted Relationships-
{existing_relationships}

-Text Window-
{input_text}
""".strip()


def merge_extractions(base, additions, extraction_cls):
    """
    Merge new entities/relationships into `base`, skipping already-seen names and
    (source, target) pairs (normalized UPPERCASE).
    Returns (merged, new_entities, new_relationships).
    """
    seen_entities = {e.name.strip().upper() for e in base.entities}
    seen_rels = {(r.source.strip().upper(), r.target.strip().upper()) for r in base.relationships}

    entities = list(base.entities)
    relationships = list(base.relationships)
    new_entities = []
    new_rels = []

    for ent in additions.entities:
        key = ent.name.strip().upper()
        if key not in seen_entities:
            entities.append(ent)
            new_entities.append(ent)
            seen_entities.add(key)

    for rel in additions.relationships:
        pair = (rel.source.strip().upper(), rel.target.strip().upper())
        if pair not in seen_rels:
            relationships.append(rel)
            new_rels.append(rel)
            seen_rels.add(pair)

    return extraction_cls(entities=entities, relationships=relationships), new_entities, new_rels


def glean_from_chunk(
    text: str,
    existing,
    extractor_mod,
    entity_types: list[str] | None = None,
    extractor_llm=None,
):
    """Run one gleaning pass over a larger (2400-token) window to catch missed items."""
    types_str = ", ".join(entity_types or extractor_mod.DEFAULT_ENTITY_TYPES)
    ent_summary = ", ".join(sorted({e.name.strip().upper() for e in existing.entities})) or "NONE"
    rel_summary = "\n".join(
        f"- {r.source.strip().upper()} -> {r.target.strip().upper()}"
        for r in existing.relationships
    ) or "NONE"

    prompt = GLEAN_PROMPT.format(
        entity_types=types_str,
        existing_entities=ent_summary,
        existing_relationships=rel_summary,
        input_text=text,
    )
    structured_llm = extractor_llm or extractor_mod.build_extractor_llm()
    return structured_llm.invoke(prompt)


def glean_saved_file(
    input_path: Path = INPUT_FILE,
    output_path: Path = OUTPUT_FILE,
    max_gleanings: int = MAX_GLEANINGS,
    entity_types: list[str] | None = None,
):
    """
    Load `output/extractions.json`, run gleaning over 2400-token windows (200 overlap),
    save updated results to `output/extractions_gleaned.json`, and print what changed.
    """
    if not input_path.exists():
        raise FileNotFoundError(
            f"{input_path} not found. Run `python graphrag/03_extractor.py` first."
        )

    chunker = _load_module("chunker_01", "01_chunker.py")
    ext = _load_module("extractor_03", "03_extractor.py")

    data = json.loads(input_path.read_text(encoding="utf-8"))
    source_text = data.get("source_text", "")
    merged = ext.ChunkExtraction.model_validate(data["extraction"])
    initial_e_count = len(merged.entities)
    initial_r_count = len(merged.relationships)

    gleaning_chunks = chunker.chunk_text(
        source_text,
        chunk_size=chunker.GLEAN_CHUNK_SIZE,
        overlap=chunker.GLEAN_CHUNK_OVERLAP,
        encoding_name=chunker.ENCODING_NAME,
    )
    print(
        f"Loaded {initial_e_count} entities & {initial_r_count} relationships from {input_path}\n"
        f"Created {len(gleaning_chunks)} gleaning window(s) "
        f"({chunker.GLEAN_CHUNK_SIZE} tokens, {chunker.GLEAN_CHUNK_OVERLAP} overlap)"
    )

    structured_llm = ext.build_extractor_llm()
    all_new_entities = []
    all_new_rels = []

    for glean_round in range(1, max_gleanings + 1):
        round_added = 0
        for j, g_chunk in enumerate(gleaning_chunks, start=1):
            t0 = time.perf_counter()
            missed = glean_from_chunk(
                g_chunk, merged, ext, entity_types=entity_types, extractor_llm=structured_llm
            )
            merged, new_e, new_r = merge_extractions(merged, missed, ext.ChunkExtraction)
            all_new_entities.extend(new_e)
            all_new_rels.extend(new_r)
            round_added += len(new_e) + len(new_r)
            print(
                f"[Glean r{glean_round} {j}/{len(gleaning_chunks)}] {time.perf_counter() - t0:.2f}s | "
                f"+{len(new_e)} entities, +{len(new_r)} rels"
            )
        if round_added == 0:
            break

    output_path.parent.mkdir(parents=True, exist_ok=True)
    updated_payload = {
        **data,
        "glean_rounds_run": max_gleanings,
        "glean_chunk_size": chunker.GLEAN_CHUNK_SIZE,
        "glean_chunk_overlap": chunker.GLEAN_CHUNK_OVERLAP,
        "added_during_gleaning": {
            "entities": [e.model_dump() for e in all_new_entities],
            "relationships": [r.model_dump() for r in all_new_rels],
        },
        "extraction": merged.model_dump(),
    }
    output_path.write_text(json.dumps(updated_payload, indent=2), encoding="utf-8")

    print(
        f"\nSaved gleaned output to {output_path}: "
        f"{initial_e_count} -> {len(merged.entities)} entities (+{len(all_new_entities)}), "
        f"{initial_r_count} -> {len(merged.relationships)} rels (+{len(all_new_rels)})"
    )
    return merged, all_new_entities, all_new_rels


if __name__ == "__main__":
    glean_saved_file()
