# Potential Improvements & Design Explorations

A running log of architectural ideas and trade-offs to explore as the GraphRAG reproduction progresses.

---

## 1. `nx.MultiDiGraph` vs. `nx.DiGraph` for Knowledge Graph Edges
- **Idea:** Instead of collapsing all relationships between `(source, target)` into a single edge in `nx.DiGraph` (where only `weight` is incremented), use `nx.MultiDiGraph` so distinct relationship types (e.g., `("Alice", "WORKS_AT", "Acme")` and `("Alice", "INVESTED_IN", "Acme")`) each keep their own edge and weight.
- **Pros of `MultiDiGraph`:**
  - Preserves exact per-relation semantics and frequencies without losing which relation had which weight.
  - Cleaner when querying specific relation types (e.g., *"only traverse `WORKS_AT` edges"*).
- **Cons / Why Microsoft GraphRAG uses `DiGraph` (or collapsed `(src, tgt)`):**
  - **Leiden Community Detection:** Community detection algorithms (like Leiden) operate on simple/weighted graphs; parallel multi-edges between the same two nodes usually have to be summed into a single weighted edge anyway.
  - **Prompt Packing (Sec. 3.1.5):** GraphRAG ranks edges by `degree(source) + degree(target)` and packs summarized edge descriptions into an 8K-token context window. Collapsing parallel edges avoids wasting tokens on repeated `(source, target)` pairs.
- **Experiment to try later:** Keep `nx.DiGraph` for the main pipeline (matching Edge et al., 2025), and test whether preserving per-relation weights in `MultiDiGraph` improves multi-hop QA accuracy before collapsing for Leiden.

---

## 2. Chunk Size, Encoding Protocol & Context Length (`01_chunker.py` & Agent Calling Files)
- **Chunk Size & Overlap (`01_chunker.py`):**
  - Benchmark `chunk_size` (e.g., `300`, `600`, `1200` tokens) and `overlap` (`50`, `100`, `200` tokens).
  - Smaller chunks improve extraction recall (fewer missed entities per LLM call) at higher API cost/latency; larger chunks reduce API calls but risk "lost in the middle" extraction drops.
- **Encoding Protocol:**
  - Compare `tiktoken` (`cl100k_base` / `o200k_base`) against Gemini's native `client.models.count_tokens(...)` to measure token-count drift (~5–15%) and decide whether to add a safety buffer when packing prompts.
- **Context Length for LLM/Agent Calling Files (`03_extractor.py`, `05_summarizer.py`, `06_map_reduce.py`):**
  - Experiment with different prompt/context window budgets (e.g., `4K`, `8K`, `32K` tokens) for community summarization and map-reduce steps to measure quality vs. latency and cost.

---

## 3. Local Embedding Model Upgrade (`local_embedder.py` & `02_vector_rag.py`)
- **Idea:** Swap `BAAI/bge-small-en-v1.5` (384-dim, 512-token context) for **`nomic-ai/nomic-embed-text-v1.5`** (768-dim, 0.52 GB) or its quantized variant **`nomic-ai/nomic-embed-text-v1.5-Q`** (0.13 GB) when running full Vector RAG vs. GraphRAG benchmarks.
- **Why it matters:**
  - **No chunk truncation:** Supports up to **8,192 tokens**, so GraphRAG's 600-token chunks and longer community summaries are embedded completely (unlike `all-MiniLM-L6-v2` at 256 tokens or `bge-*` at 512 tokens).
  - **Stronger retrieval quality & Matryoshka support:** Better semantic matching than `MiniLM` / `bge-small`, and embeddings can be truncated if needed to trade off memory/latency vs. recall.
  - **GPU-ready:** Fits comfortably inside the RTX 4050 (6 GB VRAM) using `onnxruntime-gpu` (`CUDAExecutionProvider`).
- **Experiment to try later:** Compare retrieval recall and end-to-end QA quality across `bge-small-en-v1.5`, `bge-base-en-v1.5`, `nomic-embed-text-v1.5` (and `-Q`), and Gemini cloud embeddings to measure local vs. API trade-offs.
