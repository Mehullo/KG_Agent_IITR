# Entity Resolution, Spacing & Synonym Trade-offs in GraphRAG

> Grounded in **Edge et al. (2025), *From Local to Global: A GraphRAG Approach to Query-Focused Summarization* (Sec. 3.1.3, p. 5)** and our observed `03_extractor.py` / `03b_gleaner.py` run (`"GRAPHRAG"` vs. `"GRAPH RAG"`).

---

## 1. The Problem We Observed
During our `03_extractor.py` $\rightarrow$ `03b_gleaner.py` test run on `qwen3.5-4b-text`:
- Pass 1 extracted `"GRAPHRAG"` (`TECHNOLOGY`).
- Pass 2 (gleaning) wrote `"GRAPH RAG"` (with a space) in 7 relationships, causing exact-string deduplication to treat them as 7 brand-new edges.

A naive fix—stripping all spaces (`name.replace(" ", "")`)—is dangerous:
- **`"paperback"`** (a soft-cover book, `OBJECT`/`PRODUCT`) vs. **`"paper back"`** (returning a paper, `EVENT`/`ACTION`)
- **`"makeup"`** (cosmetics) vs. **`"make up"`** (reconcile / invent)
- **`"blackboard"`** (classroom board) vs. **`"black board"`** (a piece of painted wood)

Blindly collapsing whitespace causes **over-merging**, which destroys distinct meanings and corrupts the knowledge graph.

---

## 2. The Core Trade-off: Over-Merging vs. Under-Merging

| Failure Mode | Example | Impact on GraphRAG | Reversible Downstream? |
|---|---|---|---|
| **Under-merging (False Negative)** | `"GRAPHRAG"` and `"GRAPH RAG"` stay as 2 separate nodes | Splits node degree, creates duplicate edges, uses slightly more tokens in community packing | **Mostly Yes.** Per Sec. 3.1.3, duplicates share the same neighbors (`MICROSOFT RESEARCH`, `DARREN EDGE`, `LEIDEN ALGORITHM`), so Leiden clusters them into the **same community**, and the summarization LLM naturally reconciles them in prose. |
| **Over-merging (False Positive)** | `"paperback"` and `"paper back"` collapse into 1 node | Permanently mixes unrelated descriptions, creates false multi-hop bridges between unrelated communities, and corrupts Leiden partitions | **No.** Once two unrelated concepts are merged into one hub node, community detection pulls unrelated subgraphs together and introduces hallucinations. |

### What Microsoft GraphRAG Does (Sec. 3.1.3, p. 5)
> *"In this manuscript, our analysis uses **exact string matching** for entity matching... However, softer matching approaches can be used with minor adjustments to prompts or code. Furthermore, GraphRAG is generally resilient to duplicate entities since duplicates are typically clustered together for summarization in subsequent steps."*

**Key takeaway:** In GraphRAG, **precision beats recall during entity merging**. It is far better to tolerate a few harmless duplicates than to accidentally fuse two distinct concepts.

---

## 3. A 5-Tier Approach to Safe Entity Resolution

Rather than blindly stripping spaces, combine **structural**, **lexical**, and **semantic** signals in stages:

### Tier 1 — Prompt-Level Canonicalization (Zero Risk, High Impact)
- Pass the list of already-extracted canonical entity names into `GLEAN_PROMPT` and explicitly instruct: *"Reuse the EXACT spelling of existing entities (e.g., `GRAPHRAG`, not `GRAPH RAG`)."*
- Prevents most spelling/spacing drift at generation time without touching any post-processing rules.

### Tier 2 — Lossless Lexical Normalization (Zero Risk)
Apply only transformations that **never** change meaning:
- `.strip()` leading/trailing whitespace
- `.upper()` case folding (`"GraphRAG"` $\rightarrow$ `"GRAPHRAG"`)
- Collapse **consecutive** whitespace (`"GRAPH   RAG"` $\rightarrow$ `"GRAPH RAG"`), **never** delete single spaces
- Strip stray outer quotes or trailing punctuation (`"GRAPHRAG."` $\rightarrow$ `"GRAPHRAG"`)

### Tier 3 — Type-Gated + Embedding-Verified Candidate Merging (Solves `"paperback"` vs. `"paper back"`)
Only consider merging two entities $(A, B)$ if **all 3 conditions hold**:
1. **Lexical candidate match:** `A.replace(" ", "") == B.replace(" ", "")` (or high string similarity like Levenshtein $\ge 0.90$ / hyphen removal `MAP-REDUCE` vs `MAP REDUCE`).
2. **Same `entity_type`:** Both must have the same category (`TECHNOLOGY == TECHNOLOGY`).
   - `"paperback"` (`PRODUCT`/`CONCEPT`) vs. `"paper back"` (`EVENT`/`ACTION`) fails here immediately.
3. **Semantic description similarity $\ge \tau$ (e.g. `0.85`):** Embed each entity's `name + description` using our GPU `local_embedder.py` (`bge-small-en-v1.5` or `nomic-embed-text-v1.5`) and check cosine similarity:
   - `"GRAPHRAG: A technology developed by Microsoft Research..."` vs. `"GRAPH RAG: Operates on private text corpora..."` $\rightarrow$ high similarity ($\ge 0.85$) $\rightarrow$ **SAFE MERGE**.
   - `"PAPERBACK: A book bound in stiff paper"` vs. `"PAPER BACK: Returning a document to someone"` $\rightarrow$ low similarity ($\sim 0.35$) $\rightarrow$ **DO NOT MERGE**.

### Tier 4 — Neighborhood Overlap + LLM Judge for Borderline Pairs (`0.75 <= sim < 0.85`)
For ambiguous synonyms (e.g. `"FED"` vs. `"FEDERAL RESERVE"`, `"LLM"` vs. `"LARGE LANGUAGE MODEL"`):
- Check **graph neighborhood overlap** (Jaccard similarity of their neighbors: $\frac{|N(A) \cap N(B)|}{|N(A) \cup N(B)|}$). If both connect to `JEROME POWELL` and `INTEREST RATES`, they are strong merge candidates.
- Send only the small set of borderline pairs to a cheap binary LLM verification prompt (`YES/NO: Do these two entries refer to the exact same real-world entity?`).

### Tier 5 — Reversible Alias Table (Production Best Practice)
Never throw away the original surface strings. Store:
```json
{
  "canonical_name": "GRAPHRAG",
  "aliases": ["GRAPHRAG", "GRAPH RAG"],
  "entity_type": "TECHNOLOGY",
  "descriptions": ["..."]
}
```
This keeps every merge **auditable, debuggable, and reversible**, and lets you rewrite relationship endpoints `(source, target)` through an `alias_to_canonical` dictionary in $O(1)$ time before inserting into NetworkX.

---

## 4. Complexity & Interview Trade-offs (Adobe / Amex)

| Method | Time Complexity ($V$ = entities) | Risk of Over-Merging | Extra LLM Cost |
|---|---|---|---|
| Exact match (Paper default) | $O(V)$ via hash map | None | Zero |
| Blind `.replace(" ", "")` | $O(V)$ | **High** (`paperback` bug) | Zero |
| Type-gated + Embedding cosine (Tier 3) | $O(V)$ blocking + $O(C \cdot D)$ cosine on small candidate set $C \ll V$ | Very Low | Zero (runs locally on RTX 4050) |
| All-pairs embedding + LLM judge (Tier 4) | $O(V \log V)$ with FAISS ANN + $O(B)$ LLM calls | Minimal | Low (only borderline pairs $B$) |

---

## 5. Recommended Implementation Plan for Our Pipeline
1. **Now (`03b_gleaner.py` & `04_graph_builder.py`):** Use **Tier 1 + Tier 2** as the clean baseline (matching Microsoft GraphRAG Sec. 3.1.3), plus a **strictly type-gated + space-collapsed check** only when merging gleaning additions against existing entities (or full Tier 3 using `local_embedder.py` with threshold `0.85`).
2. **Later (Phase 4 Evaluation / `08_limitation_labs.py`):** Run an ablation comparing **Exact Match** vs. **Tier 3 Embedding-Verified Resolution** on community modularity and downstream QA quality.
