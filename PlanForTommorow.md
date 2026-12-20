# Execution Plan — Phase 1 Wrap-Up & Phase 2 Launch

**Completed Already:** Striver Graph Series (G-1 to G-6), NeuralNine NetworkX Crash Course, DigitalSreeni #354 (Knowledge Graphs in NetworkX), Andrej Karpathy (*Intro to LLMs*), and `networkx 3.7` verified in your environment.

**Goal:** Knock out the **Phase 1 Milestone** (`Practice/Practice/mini_kg_practice.py` + Active Recall Checkpoint 1) in ~45–60 minutes, then immediately start **Phase 2** (`graphrag/01_chunker.py`). Keep this file open and ping me step-by-step as you code.

---

## Sprint 1: Phase 1 Milestone — `Practice/Practice/mini_kg_practice.py` (~45–60 min)
*Mode 1 (Hand-Code): Write every line yourself. Ping me after each step for review & the next skeleton.*

### Step 1 (15 min): Hardcoded Triples + Raw Adjacency Dict & `nx.DiGraph()`
- Define 5 hardcoded triples `(source, relation, target)` — include **at least one duplicate `(source, target)`** to test weight merging.
- Populate **both** in one loop:
  1. A raw Python nested dict: `adj: dict[str, dict[str, int]] = defaultdict(dict)` (if `dst` is already in `adj[src]`, increment weight; else set `1`).
  2. A NetworkX directed graph: `G = nx.DiGraph()` (check `G.has_edge(src, dst)` to increment `G[src][dst]["weight"]`, else `G.add_edge(src, dst, relation=rel, weight=1)`).
- *Interview check to answer:* Why is `adj[src][dst]` ($O(1)$ lookup) better than a list of `(dst, weight)` tuples ($O(\text{deg})$ scan) when merging duplicate edges across thousands of chunks?

### Step 2 (10 min): Top-3 Highest-Degree Nodes
- Compute and print the **top-3 highest-degree nodes** using `G.degree()` sorted in descending order.
- *GraphRAG connection:* In Sec. 3.1.5, GraphRAG prioritizes edges by `degree(source) + degree(target)` before packing into an 8K-token prompt.

### Step 3 (20 min): Hand-Written BFS Shortest Path + NetworkX Cross-Check
- Hand-write `bfs_shortest_path(adj, start, goal)` using `collections.deque` (storing `(node, path)` or a `parent` dict) + a `visited` set.
- Return the shortest path list `[start, ..., goal]` (or `None` if unreachable).
- Cross-check your BFS result against `nx.shortest_path(G, source=start, target=goal)`.

### Step 4 (5 min): Active Recall Checkpoint 1 (Notes Closed)
Answer these 3 out loud (or type them to me):
1. Why is membership lookup in a Python `dict` or `set` $O(1)$ average time, whereas checking a `list` is $O(n)$?
2. In GraphRAG (Sec. 3.1.5, p. 6), why do we sort edges by combined `degree(source) + degree(target)`? How do you compute that in 1 line of NetworkX?
3. What is the time and space complexity of BFS on a graph with $V$ vertices and $E$ edges?

---

## Sprint 2: Launch Phase 2 — `graphrag/01_chunker.py` (Rest of Session)
*Mode 1 (Hand-Code): Token-Aware Sliding-Window Chunker (600 tokens, 100-token overlap).*

### Step 1 (10 min): Setup & `tiktoken` Quick Check
- Install `tiktoken` if not already installed (`pip install tiktoken`), and verify `tiktoken.get_encoding("cl100k_base")` works in Python.
- Skim the **OpenAI `tiktoken` README** (encode/decode round-trip).

### Step 2 (35–45 min): Hand-Code `graphrag/01_chunker.py`
- Write a function `chunk_text(text: str, chunk_size: int = 600, overlap: int = 100, encoding_name: str = "cl100k_base") -> list[str]`:
  1. Encode `text` into token IDs once (`tokens = enc.encode(text)`).
  2. Slide a window over `tokens` with step `stride = chunk_size - overlap` (`500` tokens).
  3. Decode each token slice back to text (`enc.decode(tokens[i : i + chunk_size])`).
  4. Handle edge cases: empty string, `text` shorter than `chunk_size`, and `overlap >= chunk_size` validation.
- Test on a sample multi-paragraph string with small numbers first (e.g., `chunk_size=20, overlap=5`) and verify adjacent chunks share the exact 5-token overlap!

### Step 3 (Optional · 20 min): Daily CDC OA Habit (1 LeetCode Problem)
- Pick **one** from your carried-over list:
  - **LC 238 — Product of Array Except Self** (prefix/suffix, $O(n)$ time, $O(1)$ extra space), **or**
  - **LC 128 — Longest Consecutive Sequence** (hash set $O(n)$ sequence start detection).

---

## End of Session
- Run `/eod` when done so we comment today's `.py` files, update `PROGRESS.md`, and push to GitHub.
