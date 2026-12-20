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
