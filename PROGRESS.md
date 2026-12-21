# Internship Progress Tracker

- **Current Phase:** Phase 2 (Vector RAG Baseline, Local GPU Embeddings, LLM Structured Extraction & KG Builder)
- **Current Day:** Day 8 of 21 (`02_vector_rag.py`, `local_embedder.py`, and `03_extractor.py` working on RTX 4050 GPU; `04_graph_builder.py` scaffolded)
- **Workspace Paths:** Core project in `graphrag/`, LeetCode in `Practice/LeetCode/` (gitignored), drills in `Practice/GraphRAG/`
- **Pace Status:** Ahead on pipeline infrastructure (GPU FastEmbed + GPU Ollama `qwen3.5:4b` + `.env` universal config all live). Next 5-hour session focuses on turning **2.5/5 confidence** into solid mastery by hand-coding `04_graph_builder.py` and briefly redoing `03_extractor.py` Parts A–C by hand.

## Completed Learning vs. Practice
- [x] Days 1–2 Videos: CS50P Lectures 0–4
- [ ] Days 1–2 Practice: 10–15 LeetCode Easy/Medium (Arrays & Hashing) — *5/10 done (`0001_two_sum`, `0217_contains_duplicate`, `0242_valid_anagram`, `0049_group_anagrams`, `0347_top_k_frequent`)*
- [x] Day 3 Videos: Git, Classes, and Functions + Corey Schafer JSON Data + mCoding `dataclasses`
- [x] Day 3 Practice: JSON file I/O + `Entity`/`Edge` dataclasses (`Practice/GraphRAG/day3_oop_json.py`)
- [x] Days 4–5 Videos: Striver Graph Series G-1 to G-6 + NetworkX Crash Course + Knowledge Graphs in NetworkX
- [x] Phase 1 Milestone: Hand-coded `Practice/GraphRAG/mini_kg_practice.py` (nested dict + `nx.DiGraph` + top-3 degree + BFS shortest path verified against NetworkX)
- [x] Phase 2 Reading/Videos: Andrej Karpathy — *Intro to Large Language Models*, `tiktoken` docs, Structured Outputs, Pydantic (`Practice/GraphRAG/pydantic.ipynb`), and Prompt Engineering docs/videos
- [x] Phase 2 Core (`01_chunker.py`): Token-aware sliding-window chunker (600-token chunks, 100-token overlap)
- [x] Phase 2 Core (`02_vector_rag.py` + `local_embedder.py`): NumPy `O(N)` `argpartition` cosine similarity matching FAISS `IndexFlatIP`, universal `.env`-driven `DEFAULT_TOP_K`, 8K greedy context packing, and RTX 4050 GPU FastEmbed (`onnxruntime-gpu 1.32.0` + CUDA 13 + cuDNN 9)
- [x] Phase 2 Core (`03_extractor.py`): Local Ollama (`qwen3.5:4b`, 100% GPU, `num_ctx=10240`) + LangChain `ChatOllama.with_structured_output` + exponential backoff retry logic verified across 3 overlapping chunks *(revisit briefly by hand next session to lock in confidence)*
- [ ] Phase 3 Core (`04_graph_builder.py`): Hand-code entity deduplication, edge aggregation, and $k$-hop BFS *(scaffolded with Leiden/Louvain wrapper)*

## Day 8 Log (2026-12-21 — Midday Checkpoint)
- **Completed:**
  - Completed `graphrag/02_vector_rag.py`: fixed `cosine_similarity_top_k` (`axis=1`, zero-norm `1e-12` guard, `O(N)` `argpartition` + `O(k log k)` descending sort) matching `faiss_top_k` (`IndexFlatIP`) to 6 decimal places, added greedy `pack_chunks_to_context(...)` for the 8K token budget, and derived `DEFAULT_TOP_K = MAX_CONTEXT_TOKENS // CHUNK_SIZE`.
  - Created `.env` (gitignored) as the universal config for `CHUNK_SIZE`, `CHUNK_OVERLAP`, `MAX_CONTEXT_TOKENS`, `ENCODING_NAME`, and Ollama settings, wired into both `01_chunker.py` and `02_vector_rag.py`.
  - Built `graphrag/local_embedder.py` using FastEmbed (`BAAI/bge-small-en-v1.5`) and enabled RTX 4050 GPU acceleration via `onnxruntime-gpu 1.32.0` + CUDA 13 + cuDNN 9.
  - Built and verified `graphrag/03_extractor.py` using LangChain (`langchain-ollama`) + local `qwen3.5:4b` running `100% GPU` (`num_gpu=-1`, `keep_alive="30m"`, `reasoning=False`, `num_ctx=10240`, Gemini Vertex AI path commented out for later benchmarking); verified across 3 overlapping chunks (`38.06s` total, catching real cross-chunk `"GRAPH RAG"` vs `"GraphRAG"` entity drift).
  - Scaffolded `graphrag/04_graph_builder.py` with Mode-1 TODOs (`build_knowledge_graph`, `bfs_subgraph`) and Mode-2 Leiden/Louvain community detection wrapper.
  - Added Section 3 (`nomic-ai/nomic-embed-text-v1.5` 8K-context upgrade) to `PotentialImprovements.md`.
  - Energy: **Very high (5/5)** | Confidence: **2.5/5** (wants a brief hands-on revisit of `02_vector_rag.py` / `03_extractor.py`).
- **Next 5-Hour Session Plan (Today):**
  - **Block 1 (1 hr — Confidence Builder):** Briefly audit & redo Parts A–B of `03_extractor.py` (Pydantic `Field` constraints + exponential backoff retry loop) from scratch without peeking, and explain `02_vector_rag.py` cosine vs. FAISS out loud.
  - **Block 2 (2 hrs — Mode 1 Hand-Code):** Implement `Part A` (`build_knowledge_graph`) and `Part B` (`bfs_subgraph`) in `graphrag/04_graph_builder.py`, then pipe the 3 real `03_extractor.py` outputs directly into `04_graph_builder.py` and inspect community detection.
  - **Block 3 (1 hr — End-to-End Wiring):** Connect `01_chunker.py` -> `03_extractor.py` -> `04_graph_builder.py` on a multi-paragraph text and save the resulting graph JSON.
  - **Block 4 (1 hr — CDC OA Habit):** Solve 1–2 carried-over LeetCode problems (`LC 238` Product of Array Except Self / `LC 128` Longest Consecutive Sequence).

## Day 7 Log (2026-12-20)
- **Completed:**
  - Completed Phase 1 Milestone (`Practice/GraphRAG/mini_kg_practice.py`) and organized practice notebooks/scripts under `Practice/GraphRAG/`.
  - Watched Andrej Karpathy — *Intro to Large Language Models*, read `tiktoken` docs, and studied Structured Outputs, Pydantic (`Practice/GraphRAG/pydantic.ipynb`), and Prompt Engineering docs/videos.
  - Hand-coded `graphrag/01_chunker.py` (token-aware sliding-window chunker with input validation and trailing-window termination) and scaffolded `graphrag/02_vector_rag.py`.
  - Documented `nx.MultiDiGraph` vs. `nx.DiGraph` trade-offs in `PotentialImprovements.md` and added the *Lost in the Middle* paper to `ResearchPapers/Related papers/`.
  - Energy/confidence level: **4/5**.
- **Carried Over:**
  - Remaining 2–3 LeetCode Arrays & Hashing problems (`LC 238`, `LC 128`) + minor `list` vs `list_` typo in `Practice/LeetCode/0049_group_anagrams.py`.
- **Tomorrow's First Step (Day 8 — 8-hour budget):**
  - **Block 1 (2.5 hrs):** Hand-code `graphrag/02_vector_rag.py` — implement `cosine_similarity_top_k` in NumPy, `faiss_top_k` with normalized `IndexFlatIP`, verify identical indices/scores, and wire up Gemini embeddings + baseline answer generation.
  - **Block 2 (3.5 hrs):** Start `graphrag/03_extractor.py` — build the LLM API client with exponential backoff/retry logic and Pydantic structured models for entity/relationship extraction (we can Mode-2 delegate the Appendix E prompt template once your schema is ready).
  - **Block 3 (1 hr):** Set up a sample corpus loader (Mode 2) and run `01_chunker.py` -> `02_vector_rag.py` end-to-end.
  - **Block 4 (1 hr):** CDC OA habit — solve `LC 238` / `LC 128` (1–2 problems) + quick active recall on cosine similarity vs. inner product and token window trade-offs.

## Slipped / Carried-Over Tasks
- Remaining 2–3 LeetCode Arrays & Hashing problems (`LC 238`, `LC 128`)
- Fix minor `list` vs `list_` typo in `Practice/LeetCode/0049_group_anagrams.py`
