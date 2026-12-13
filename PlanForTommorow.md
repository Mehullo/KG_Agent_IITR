# Plan for Tomorrow — Day 4/5 Wrap-Up (5-Hour Budget)

**Goal:** Finish Phase 1 (Days 1–5) of the 21-Day Roadmap by completing your NetworkX learning in a tight **2-hour morning block**, using your **2-hour focused study block** to hand-code the Phase 1 Milestone (`Practice/Practice/mini_kg_practice.py`) + 1–2 LeetCode problems, and using your **1-hour jamming block** for Active Recall Checkpoint 1 and free-form graph experimentation—so you enter **Phase 2 (Day 6: Tokens, Chunking & Vector RAG)** on schedule.

---

## Grounded Pacing Check on Your Reading List

Your full reading/video list adds up to **~190–205 minutes (~3.25 hrs)** at 1× speed. To protect your **2h focused coding** and **1h jamming** blocks inside a 5-hour day, trim the morning learning block to **120 minutes** by using `1.25×–1.5×` playback and treating docs as reference lookups:

| Resource | Time Budget | How to Consume It |
| :--- | :--- | :--- |
| **1. NeuralNine — NetworkX Crash Course** (38m) | **25 min** (at 1.5×) | Focus on `nx.Graph()`, `nx.DiGraph()`, `add_edge(..., weight=...)`, `G.degree` / `in_degree` / `out_degree`, `nx.shortest_path`, `nx.connected_components`. **Skip `MultiGraph`.** |
| **2. DigitalSreeni — 354 Knowledge Graphs in NetworkX** (46m) | **35 min** (at 1.25–1.5×) | Focus on node/edge attribute dicts, directed paths, `greedy_modularity_communities` (preview of Day 13 Leiden!), `all_simple_paths`, and `.graphml` save/load. |
| **3. Advancing Analytics — Graph Analysis in NetworkX** (15m) | **15 min** | Focus on `nx.from_pandas_edgelist`, `nx.set_node_attributes`, and list comprehensions over `G.nodes(data=True)` and `G.neighbors()`. |
| **4. NetworkX 3.7 Official Tutorial** | **30 min** (skim) | Read only: Creating a graph, Nodes/Edges, `G.adj` / `G.degree`, Attributes, `DiGraph`, File I/O. **Skip** Multigraphs, stochastic generators, backends. |
| **5. Buffer / Setup (`pip install networkx`)** | **15 min** | Verify `import networkx as nx` works in your venv; jot down any syntax questions. |
| **Skip (unless extra time in Jamming)** | *0 min* | **Hackers Realm** (redundant if DigitalSreeni clicked) & **nx-guides DAG/Topo Sort** (move to Jamming if curious). |

---

## 5-Hour Schedule (300 Minutes Total)

### Block 1: Morning Learning (2 Hours · 0:00 – 2:00)
- **0:00 – 1:45:** Run through Resources 1–4 above (strictly stop videos at 1:45).
- **1:45 – 2:00:** `pip install networkx` in your project venv + 10-min break.

### Block 2: Focused Study — Hand-Code Without LLM Assistance (2 Hours · 2:00 – 4:00)
*Per the Roadmap (`Phase 1 Milestone`), this is **Mode 1 (Hand-Code)**. Build `mini_kg_practice.py` yourself using `/coach` only if stuck.*

1. **2:00 – 3:10 (70 min) — Hand-Code `Practice/Practice/mini_kg_practice.py`:**
   - Start from 5 hardcoded text sentences (or triples `(source, relation, target)`).
   - Store them in **both**:
     1. A **raw Python adjacency dictionary** (`dict[str, list[tuple[str, str]]]` or `dict[str, dict[str, int]]`).
     2. A **NetworkX `DiGraph`** (`nx.DiGraph()`).
   - **Merge duplicate edges** by incrementing an integer `weight` attribute.
   - **Compute the top-3 highest-degree nodes** (using `G.degree()`).
   - **Hand-write BFS** (using `collections.deque` + a `visited` set) on your raw adjacency dict to find the shortest path between two entities, and cross-check it against `nx.shortest_path(...)`.
2. **3:10 – 3:50 (40 min) — LeetCode Arrays & Hashing Wrap-Up (1–2 problems):**
   - **LC 238 — Product of Array Except Self** (20 min cap)
   - **LC 128 — Longest Consecutive Sequence** (20 min cap)
   - *(Optional 2-min fix)*: Clean up `list` vs `list_` in `Practice/LeetCode/0049_group_anagrams.py`.
3. **3:50 – 4:00 (10 min) — Break.**

### Block 3: Excess / Jamming Hour (1 Hour · 4:00 – 5:00)
1. **4:00 – 4:15 (15 min) — Active Recall Checkpoint 1 (Notes Closed, Answer Out Loud):**
   - Why is membership lookup in a Python `dict` or `set` $O(1)$ average time, whereas in a `list` it is $O(n)$?
   - In GraphRAG (Sec. 3.1.5, p. 6), why do we sort edges by `degree(source) + degree(target)`? How do you compute that in 1 line of NetworkX?
   - What is the time and space complexity of BFS on a graph with $V$ vertices and $E$ edges?
2. **4:15 – 4:50 (35 min) — Jamming Ideas (Pick 1–2):**
   - Load your `entities.json` from Day 3 into a NetworkX `DiGraph` and export it to `.graphml` (DigitalSreeni pattern).
   - Run `nx.community.greedy_modularity_communities` on your mini graph to preview how Day 13 community detection groups nodes.
   - Or skim the `nx-guides` **DAG & Topological Sort** notebook / solve 1 Graph BFS/DFS warm-up (**LC 200 — Number of Islands**).
3. **4:50 – 5:00 (10 min) — Run `/eod`** to comment `mini_kg_practice.py`, update `PROGRESS.md`, and push to GitHub.
