# Plan for Tomorrow (4-Hour Focused Execution Plan)

**Goal:** Clear the Day 3 OOP + JSON backlog by learning the exact Python concepts needed, hand-coding `Practice/Practice/day3_oop_json.py` with `/coach`, knocking out 2–3 more Arrays & Hashing LeetCode problems, and closing with `/eod` so you start **Day 4 (Graphs & BFS/DFS)** with a clean slate.

> [!IMPORTANT]
> **Path Check:** Your workspace uses `Practice/Practice/day3_oop_json.py` (not `Practice Files/Practice/...`). Also, `Practice/` is currently listed in `.gitignore`—keep that in mind if you ever want your practice scripts pushed to GitHub.

---

## 1. Realistic 4-Hour Schedule (240 Minutes Total)

| Time Block | Duration | Focus | Deliverable |
| :--- | :--- | :--- | :--- |
| **0:00 – 0:25** | 25 min | **Learn Part 1:** `@dataclass`, `field(default_factory=...)`, `__post_init__`, `asdict()` | Understand every piece of `Entity` & `Edge` |
| **0:25 – 0:50** | 25 min | **Learn Part 2:** `@classmethod`, `json.dump`/`json.load`, `with open`, `try/except`, & the JSON tuple-key rule | Know how to persist & reload custom Python objects |
| **0:50 – 1:15** | 25 min | **Hands-On REPL Warmup:** 3 tiny 5-line experiments in Python terminal | Zero syntax surprises when you start coding |
| **1:15 – 1:25** | 10 min | **Break** | Step away from the screen |
| **1:25 – 1:50** | 25 min | **`/coach` Session — Part A:** Model `Entity` & `Edge` dataclasses + `__post_init__` | Data models done in `day3_oop_json.py` |
| **1:50 – 2:20** | 30 min | **`/coach` Session — Part B:** Build `MiniGraphStore` (`add_entity`, `add_edge` aggregation) | In-memory KG store working |
| **2:20 – 2:45** | 25 min | **`/coach` Session — Part C:** `save_to_json`, `load_from_json` (`@classmethod`), error handling + 5-fact test | Full round-trip test passing |
| **2:45 – 2:55** | 10 min | **Quick Polish:** Fix the tiny `list` vs `list_` typo in `0049_group_anagrams.py` & re-run tests | Clean, runnable Day 3 codebase |
| **2:55 – 3:05** | 10 min | **Break** | Reset for DSA |
| **3:05 – 3:50** | 45 min | **LeetCode Backlog (2–3 problems):** Arrays & Hashing wrap-up | 7–8 total Arrays & Hashing problems done |
| **3:50 – 4:00** | 10 min | **Run `/eod`** | Commented code, updated `PROGRESS.md`, pushed to GitHub |

---

## 2. Curated Learning Resources & Exactly How to Use Them

Do **not** watch 2-hour tutorials from start to finish. Use these exact resources in **targeted-reading mode** during the first 50 minutes:

### Topic A: `@dataclass`, `default_factory`, `__post_init__`, and `asdict()` (25 min)

1. **Primary Reference — Python Official Docs: `dataclasses`**
   - **Link:** https://docs.python.org/3/library/dataclasses.html
   - **How to use it (read ONLY these 4 sections, ~12 min):**
     1. Top intro example (`@dataclass` with type annotations & default values).
     2. **`dataclasses.field()` — specifically `default_factory`:** Understand *why* you must write `descriptions: list[str] = field(default_factory=list)` instead of `descriptions: list[str] = []` (mutable defaults are shared across instances in Python — a favorite Adobe/Amex interview trap!).
     3. **Post-init processing (`__post_init__`):** Runs automatically right after the generated `__init__`. Use this to normalize `self.name = self.name.strip().upper()`.
     4. **`dataclasses.asdict()`:** Recursively converts a dataclass instance into a plain Python `dict` ready for JSON serialization.
2. **Visual Walkthrough (if docs feel dry) — Real Python: Data Classes in Python**
   - **Link:** https://realpython.com/python-data-classes/
   - **How to use it (~10 min):** Jump directly to the headings **"Basic Data Classes"**, **"Default Values"**, and **"Flexible Default Values (`default_factory`)"**. Skip "Inheritance" and "Optimizing Data Classes (`slots`)" for now.

### Topic B: Classes, Dicts with Tuple Keys, `@classmethod`, JSON I/O & Exceptions (25 min)

1. **CS50P Lecture Notes (Fastest refresher since you already watched CS50P):**
   - **File I/O (Lecture 6):** https://cs50.harvard.edu/python/2022/notes/6/ — Skim the `with open(...)` section. Always use `with open(filepath, "w", encoding="utf-8") as f:` so files close automatically even if an exception occurs.
   - **Exceptions (Lecture 3):** https://cs50.harvard.edu/python/2022/notes/3/ — Skim `try / except` with specific exception types (`FileNotFoundError`, `json.JSONDecodeError`). Never use a bare `except:`.
   - **OOP & `@classmethod` (Lecture 8):** https://cs50.harvard.edu/python/2022/notes/8/ — Jump directly to **Class Methods** (`@classmethod`, `def load_from_json(cls, filepath):`). Understand that `cls(...)` creates and returns a new instance of `MiniGraphStore` without needing an existing object first.
2. **Python Official Docs: `json` module**
   - **Link:** https://docs.python.org/3/library/json.html
   - **How to use it (~10 min):** Read ONLY the top **"Basic Usage"** section and the function signatures for:
     - `json.dump(obj, fp, indent=2)` — writes directly to an open file object (`dump` = file, `dumps` = string).
     - `json.load(fp)` — reads JSON from an open file object back into Python dicts/lists.
     - `json.JSONDecodeError` — raised when a file exists but contains malformed/corrupt JSON.
3. **Critical Gotcha to Understand Before Coding (JSON + Tuple Keys):**
   - In Python, `self.edges` uses `tuple[str, str]` keys like `("MICROSOFT", "GRAPHRAG")`, which is great for O(1) lookups in memory.
   - **However, JSON object keys MUST be strings** (`str`), not tuples! Calling `json.dump(self.edges, f)` directly will raise a `TypeError`.
   - **Clean GraphRAG pattern:** When saving to JSON, serialize `entities` and `edges` as **lists of dicts** using `[asdict(e) for e in self.entities.values()]` and `[asdict(edge) for edge in self.edges.values()]`. When loading back in `load_from_json(cls, filepath)`, loop through those lists and rebuild `Entity(**item)` / `Edge(**item)` into the dicts!

---

## 3. 25-Minute REPL Warmup (Minutes 0:50 – 1:15)

Open your terminal, run `python`, and test these 3 micro-experiments (5–8 min each) **before** starting `/coach`:

1. **Experiment 1 (Dataclass + `__post_init__`):** Create a tiny `@dataclass` with one string field and a `__post_init__` that strips whitespace and uppercases it. Print the instance and `asdict(instance)`.
2. **Experiment 2 (Tuple Key Dict):** Create `d = {}`, set `d[("A", "B")] = 1`, check `("A", "B") in d`, and increment it. Try `json.dumps(d)` just to see the `TypeError` firsthand so you remember why you serialize as a list of dicts.
3. **Experiment 3 (JSON + `try/except`):** Write a small dict to `test.json` with `json.dump(..., indent=2)`, read it back with `json.load(...)`, then try loading `"does_not_exist.json"` inside a `try/except FileNotFoundError` block. Delete `test.json` after.

---

## 4. The 90-Minute `/coach` Build Session (`Practice/Practice/day3_oop_json.py`)

Invoke `/coach` in Antigravity and work through the 3 stages in order (hand-coding every line yourself):

### Stage 1 (25 min): Model Your GraphRAG Objects (`@dataclass`)
- `Entity`: `name: str`, `entity_type: str`, `descriptions: list[str]` (use `field(default_factory=list)`!).
- `__post_init__` on `Entity`: normalize `self.name` via `strip().upper()`.
- `Edge`: `source: str`, `target: str`, `relation: str`, `weight: int = 1`.
  - *Bonus check:* Should `Edge.__post_init__` also normalize `source` and `target` so `"microsoft"` and `"Microsoft "` always map to the same edge key? Think about this with `/coach`!

### Stage 2 (30 min): Build `MiniGraphStore` with O(1) Aggregation
- Attributes: `self.entities: dict[str, Entity]` and `self.edges: dict[tuple[str, str], Edge]`.
- `add_entity(self, name: str, entity_type: str, description: str)`:
  - Normalize the lookup key (`name.strip().upper()`).
  - If the entity already exists in `self.entities`, append `description` to its `descriptions` list (instead of overwriting).
  - Otherwise, create and store a new `Entity`.
- `add_edge(self, source: str, target: str, relation: str)`:
  - Normalize `(source, target)` into a tuple key.
  - If `(src, tgt)` already exists in `self.edges`, increment `weight` by `1`.
  - Otherwise, create and store a new `Edge`.

### Stage 3 (25 min): JSON Persistence + Error Handling + Round-Trip Test
- `save_to_json(self, filepath: str)`:
  - Convert entities and edges using `dataclasses.asdict()` and write with `json.dump(..., indent=2)`.
- `load_from_json(cls, filepath: str)` (`@classmethod`):
  - Wrap `open` + `json.load` in `try / except FileNotFoundError` and `except json.JSONDecodeError` (return an empty `cls()` or log a clean error message).
  - Reconstruct `Entity` and `Edge` objects and populate the new `MiniGraphStore` instance.
- **Verification Test (`if __name__ == "__main__":`):**
  - Insert 5 hardcoded facts (including at least 2 duplicate entity mentions with different descriptions, and 2 duplicate edges).
  - Save to JSON, reload into a fresh `MiniGraphStore`, and assert/print that:
    - Duplicate entities merged their `descriptions` list (len == 2, not overwritten).
    - Duplicate edges incremented `weight` to `2` (no duplicate edge entry).
    - Reloaded store matches the original store.

---

## 5. LeetCode Arrays & Hashing Wrap-Up (45 min)

Today you knocked out 5 core Hashing problems (`0001`, `0049`, `0217`, `0242`, `0347`). Tomorrow, do **2–3 more** (15 min each, max 20 min before checking the pattern) to close out the Days 1–2 set:

1. **LC 238 — Product of Array Except Self** (Medium — prefix/suffix arrays, O(n) time, O(1) extra space)
2. **LC 128 — Longest Consecutive Sequence** (Medium — hash set O(n) sequence start detection)
3. *(Optional if time permits)* **LC 125 — Valid Palindrome** (Easy — two pointers warmup)

> [!TIP]
> Also spend 2 minutes fixing the typo in `Practice/LeetCode/0049_group_anagrams.py` lines 28–29 (`list[...]` -> `list_[...]` and `tuple(list)` -> `tuple(list_)`), then run the file locally to verify it passes.

---

## 6. Why Every Piece Tomorrow Pays Off Twice (GraphRAG + Interviews)

- **`Entity` / `Edge` + `__post_init__` normalization** -> Reused directly in `graphrag/03_extractor.py` and `graphrag/04_graph_builder.py` so LLM extractions like `"OpenAI"`, `"openai "`, and `"OPENAI"` collapse into one KG node.
- **Dict aggregation (`dict[str, Entity]`, `dict[tuple[str, str], Edge]`)** -> O(1) average lookup/merge time, avoiding O(V) or O(E) linear scans when building a graph over thousands of chunks.
- **JSON checkpointing (`save_to_json` / `load_from_json`)** -> Saves LLM API costs during Phase 3–4 by caching extracted graphs to disk so you don't re-call the LLM on every run.
- **Interview ROI (Adobe / Amex):** Mutable default argument bug (`field(default_factory=list)`), hashable vs. unhashable dict keys (`tuple` vs `list`), JSON serialization constraints, and defensive file I/O.
