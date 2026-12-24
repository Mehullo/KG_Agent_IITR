# Internship Progress Tracker

- **Current Phase:** Phase 3 In Progress (`04_graph_builder.py` + Hierarchical Leiden Complete -> Next: `05_summarizer.py`)
- **Current Day:** Day 10 of 21 (`03_extractor.py` post-gleaning confidence filter + `04_graph_builder.py` KG builder, canonical LLM summarization, strict `leidenalg` hierarchy, isolated-node segregation & component-aware plotting all verified locally)
- **Workspace Paths:** Core project in `graphrag/`, artifacts in `output/`, LeetCode in `Practice/LeetCode/` (gitignored), notes in `PotentialImprovements.md` (gitignored)
- **Pace Status:** Phase 3 KG + Leiden pipeline verified end-to-end on RTX 4050 (`qwen3.5-4b-text` + `leidenalg`). Ready for `05_summarizer.py` (bottom-up community summaries, Edge et al. Sec. 3.1.5)!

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
- [x] Phase 2 Core (`00_dataset_loader.py`): Normalized loader for *MultiHop-RAG* (`yixuantt/MultiHopRAG`) & *Behind the Tech* (`kevin_scott_podcasts`) into uniform JSONL with deterministic seeded `--sample-fraction` slicing (`seed=42`)
- [x] Phase 2 Core (`03_extractor.py` + `03b_gleaner.py`): Local Ollama (`qwen3.5-4b-text`, 2.6 GB, 100% GPU) + OpenAI-compatible vLLM backend (`llama-3.3-70b`, `gpt-oss-120b`, `qwen-3.8-27b` presets), strict per-model output isolation (`output/<model_slug>/<dataset>/`), async concurrency (`MAX_CONCURRENCY`), and resumable append-only JSONL checkpointing
- [x] Phase 3 Core (`04_graph_builder.py` + `04b_compare_models.py`): Entity normalization, exact-string set dedup, occurrence-count edge weights, single-pass LLM canonical summarization, $k$-hop BFS, strict hierarchical Leiden (`leidenalg`), degree-0 segregation, component-aware plotting, and 3-model side-by-side CSV/MD benchmark comparator

## Day 10 Log (2026-12-24)
- **Completed:**
  - Created `graphrag/00_dataset_loader.py` (Mode 2): downloads & normalizes both Microsoft GraphRAG paper datasets (`yixuantt/MultiHopRAG` `corpus` + separate `MultiHopRAG` queries, and `kevin_scott_podcasts` from `microsoft/graphrag-benchmarking-datasets`) into uniform `{"doc_id", "title", "text", "source"}` JSONL under `data/` with deterministic seeded `--sample-fraction` (`seed=42`).
  - Added `.env.example` with universal, Ollama, and remote DGX vLLM settings (`VLLM_BASE_URL`, `VLLM_API_KEY`, `MAX_CONCURRENCY=16`).
  - Upgraded `graphrag/03_extractor.py` for 3-model vLLM benchmarking (`llama-3.3-70b`, `gpt-oss-120b` with `reasoning_effort="low"`, `qwen-3.8-27b` with `enable_thinking=False`) with lazy-imported `ChatOpenAI`, strict isolated folders (`output/<model_slug>/<dataset>/`), `asyncio.Semaphore` concurrency, append-only JSONL checkpointing/resume, and pilot evaluation reports (`run_metrics.json` / `pilot_report.json`) — keeping Pydantic schemas, confidence filtering, and in-chat logit-gated gleaning 100% intact.
  - Created `graphrag/04b_compare_models.py` (Mode 2): scans isolated model folders for a given `--dataset` and exports side-by-side CSV & Markdown tables (Schema Validity %, Throughput, Runtime, Unique Entities/Edges, Gleaning Lift, Drift Rate, Avg Degree, GCC %, Leiden Modularity) to `output/comparison/`.
  - Verified locally via 3-chunk Ollama dry run (`qwen3.5-4b-text`) under `output/qwen3.5-4b-text/dry_run/`: chunk 1 (`dry_003__c0000`) ran in pilot pass (`29.40s`, `11e/8r`), full 3-chunk pass resumed cleanly (`already_done=1`, `pending=2`, `34.77s`), achieving `3/3 (100%)` schema validity, `23` unique entities, `20` unique edges, `0%` name drift, and clean comparison export.
  - Earlier on Day 10: updated `03_extractor.py` post-gleaning confidence filter (`0.4`), built full `04_graph_builder.py` (canonical LLM summarization, strict `leidenalg` hierarchy, isolated-node segregation & component-aware plotting), and logged `#2` & `#3` in `PotentialImprovements.md`.
- **Tomorrow's First Step (Day 11):**
  - Build `05_summarizer.py` for bottom-up community report generation (Edge et al., 2025, Sec. 3.1.5) reading directly from `output/knowledge_graph.json`, plus consider an orphan-entity gleaning trigger in `03_extractor.py`.

## Day 9 Log (2026-12-22)
- **Completed:**
  - Deep-audited `graphrag/02_vector_rag.py`: added `reserved_input_tokens` + `output_buffer_tokens=512` to `pack_chunks_to_context(...)` and clarified dot-product shapes, Introselect (`argpartition`), contiguous arrays, and `query_vec` pooling.
  - Refactored `graphrag/03_extractor.py`: replaced manual 22-line `call_with_retry` with LangChain's built-in `.with_retry(stop_after_attempt=3, wait_exponential_jitter=True)`, removed redundant `+2048` context buffer, switched `.env` to trimmed text-only `qwen3.5-4b-text` (`2.6 GB`), and added JSON persistence to `output/extractions.json`.
  - Added dual-chunking (`chunk_document_dual`: `600/100` for extraction + `2400/200` for gleaning) in `graphrag/01_chunker.py` and extracted the gleaning loop into `graphrag/03b_gleaner.py`.
  - Ran full end-to-end GPU pipeline (`03_extractor.py` -> `03b_gleaner.py`): Pass 1 extracted **15 entities, 13 rels** (`44.49s`); Pass 2 added **+1 entity (`COMMUNITIES`, fixing a dangling node!) and +10 rels** (`28.59s`, including **+3 genuinely new** `DENSE EMBEDDINGS` edges and **7 duplicates** from `"GRAPH RAG"` vs. `"GRAPHRAG"` spacing drift + `strength: 1` default).
  - Created `EntityResolution_Analysis.md` analyzing over-merging (`"paperback"` vs `"paper back"`) vs. under-merging and a 5-tier resolution strategy grounded in Edge et al. (2025) Sec. 3.1.3.
  - Removed `PotentialImprovements.md` from git tracking and added it to `.gitignore` (kept locally).
- **Carried Over:**
  - Hand-code `Part A` (`build_knowledge_graph`) and `Part B` (`bfs_subgraph`) in `graphrag/04_graph_builder.py`.
  - Add 1–10 strength rubric & canonical entity reuse instructions to `03b_gleaner.py` (`GLEAN_PROMPT`).
  - Remaining 2–3 LeetCode Arrays & Hashing problems (`LC 238`, `LC 128`).
- **Tomorrow's First Step (Day 10):**
  - Implement `Part A` (`build_knowledge_graph`) and `Part B` (`bfs_subgraph`) in `graphrag/04_graph_builder.py`, and feed `output/extractions_gleaned.json` directly into it to inspect graph density and Leiden/Louvain communities.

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
