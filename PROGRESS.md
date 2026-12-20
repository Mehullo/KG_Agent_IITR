# Internship Progress Tracker

- **Current Phase:** Phase 2 (Chunking, Vector RAG Baseline & LLM Structured Extraction)
- **Current Day:** Day 7 of 21 (Phase 1 complete; `01_chunker.py` built; moving to `02_vector_rag.py` + `03_extractor.py` tomorrow)
- **Workspace Paths:** Core project in `graphrag/`, LeetCode in `Practice/LeetCode/` (gitignored), drills in `Practice/GraphRAG/`
- **Pace Status:** Strong momentum — Phase 1 Milestone cleared, `01_chunker.py` complete, and LLM/Pydantic/Tiktoken reading done. Tomorrow has an **8-hour** block to knock out Vector RAG (`02_vector_rag.py`) and launch structured extraction (`03_extractor.py`).

## Completed Learning vs. Practice
- [x] Days 1–2 Videos: CS50P Lectures 0–4
- [ ] Days 1–2 Practice: 10–15 LeetCode Easy/Medium (Arrays & Hashing) — *5/10 done (`0001_two_sum`, `0217_contains_duplicate`, `0242_valid_anagram`, `0049_group_anagrams`, `0347_top_k_frequent`)*
- [x] Day 3 Videos: Git, Classes, and Functions + Corey Schafer JSON Data + mCoding `dataclasses`
- [x] Day 3 Practice: JSON file I/O + `Entity`/`Edge` dataclasses (`Practice/GraphRAG/day3_oop_json.py`)
- [x] Days 4–5 Videos: Striver Graph Series G-1 to G-6 + NetworkX Crash Course + Knowledge Graphs in NetworkX
- [x] Phase 1 Milestone: Hand-coded `Practice/GraphRAG/mini_kg_practice.py` (nested dict + `nx.DiGraph` + top-3 degree + BFS shortest path verified against NetworkX)
- [x] Phase 2 Reading/Videos: Andrej Karpathy — *Intro to Large Language Models*, `tiktoken` docs, Structured Outputs, Pydantic (`Practice/GraphRAG/pydantic.ipynb`), and Prompt Engineering docs/videos
- [x] Phase 2 Core (`01_chunker.py`): Token-aware sliding-window chunker (600-token chunks, 100-token overlap)
- [ ] Phase 2 Core (`02_vector_rag.py`): NumPy cosine similarity + FAISS `IndexFlatIP` + Gemini embeddings baseline *(scaffolded)*
- [ ] Phase 2 Core (`03_extractor.py`): LLM API client + retry logic + Pydantic structured entity/relationship extraction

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
