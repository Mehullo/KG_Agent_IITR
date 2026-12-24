"""
Phase 3 — Knowledge Graph Builder, Canonical Description Summarizer & Hierarchical Leiden

Faithfully implements Edge et al. (2025), Sections 3.1.3 & 3.1.4:
  1. Entity & Edge Aggregation (`build_knowledge_graph`):
     - Normalizes entity names (`strip` + `upper` + collapsed internal whitespace).
     - Preserves all unique raw descriptions via exact-string set deduplication
       (no semantic similarity gate, avoiding recall loss on incremental facts).
     - Aggregates duplicate edges into a single undirected edge with `weight = occurrence count`
       (`weight += 1` per extraction occurrence; no LLM `strength` score stored).
     - Drops self-loops and guarantees every edge endpoint exists as a typed node.
  2. Canonical Description Summarization (`summarize_graph_descriptions`):
     - Post-pass over nodes and edges: skips LLM when `len(raw_descriptions) <= 1`.
     - Prompts local Ollama ONCE per multi-description element to synthesize a single
       canonical description retaining ALL distinct facts.
     - Logs a warning whenever combined raw descriptions exceed 600 tokens
       (Lost-in-the-Middle risk tracked in `PotentialImprovements.md`).
  3. Graph Traversal (`bfs_subgraph`):
     - $k$-hop BFS using `collections.deque` for local neighborhood retrieval.
  4. Hierarchical Leiden Community Detection (`detect_hierarchical_communities`):
     - Recursive Leiden partitioning (`leidenalg` + `igraph`, Louvain fallback) until
       leaf communities cannot be subdivided further, producing MECE partitions at
       every level `C0, C1, ...` (Edge et al., 2025, Sec. 3.1.4 & 4.1.2).
  5. Persistence & Visualization (`save_graph`, `load_graph`, `plot_knowledge_graph`):
     - Exports `output/knowledge_graph.json` for `05_summarizer.py` and plots
       degree-sized, community-colored graphs to `output/knowledge_graph.png`.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import sys
import time
from collections import deque
from pathlib import Path

import matplotlib
import networkx as nx
import tiktoken
from dotenv import load_dotenv

matplotlib.use("Agg")  # Headless rendering so plotting never blocks CLI execution.
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

ENCODING_NAME = os.getenv("ENCODING_NAME", "cl100k_base")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5-4b-text")
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "10240"))
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"
LONG_DESCRIPTION_TOKEN_LIMIT = 600

logger = logging.getLogger(__name__)

# Prompt adapted from Microsoft GraphRAG entity/relationship summarization step (Sec. 3.1.3)
DESCRIPTION_SUMMARIZE_PROMPT = """
You are a precise knowledge-graph editor.
Given the following list of descriptions extracted from multiple text chunks for the {element_kind} "{element_name}",
synthesize them into ONE concise, cohesive canonical description.

Rules:
1. Identify and retain EVERY distinct fact, attribute, role, metric, date, and relationship mentioned across ALL descriptions.
2. Merge redundant phrasing without dropping any unique detail.
3. Do NOT invent or assume any information outside the provided descriptions.
4. Output ONLY the final canonical description as plain text (no bullet points, no markdown headers, no preamble).

Descriptions:
{descriptions_block}

Canonical Description:
""".strip()


def _load_extractor():
    """Import sibling script `03_extractor.py` despite the leading digits."""
    if "extractor_03" in sys.modules:
        return sys.modules["extractor_03"]
    path = Path(__file__).resolve().parent / "03_extractor.py"
    spec = importlib.util.spec_from_file_location("extractor_03", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["extractor_03"] = module
    spec.loader.exec_module(module)
    return module


def normalize_name(name: str) -> str:
    """Lossless canonical normalization: strip, uppercase, and collapse repeated spaces."""
    return " ".join(name.strip().upper().split())


def count_tokens(text: str, encoding_name: str = ENCODING_NAME) -> int:
    """Count BPE tokens using tiktoken."""
    enc = tiktoken.get_encoding(encoding_name)
    return len(enc.encode(text))


def _append_unique_description(desc_list: list[str], seen_set: set[str], raw_desc: str) -> None:
    """Exact-string set deduplication preserving insertion order (no semantic gating)."""
    cleaned = " ".join(raw_desc.strip().split())
    if cleaned and cleaned not in seen_set:
        seen_set.add(cleaned)
        desc_list.append(cleaned)


def load_chunk_extractions(filepath: Path) -> list:
    """
    Load per-chunk `ChunkExtraction` objects from `output/extractions.json`.
    Supports both the new `chunk_extractions` list format and legacy single `extraction` format.
    """
    ext = _load_extractor()
    payload = json.loads(filepath.read_text(encoding="utf-8"))

    if "chunk_extractions" in payload:
        return [ext.ChunkExtraction.model_validate(item) for item in payload["chunk_extractions"]]
    if "extraction" in payload:
        return [ext.ChunkExtraction.model_validate(payload["extraction"])]
    raise ValueError(f"Unrecognized extraction JSON format in {filepath}")


# ---------------------------------------------------------------------------
# STEP 1: Knowledge Graph Construction (Entity & Edge Aggregation)
# ---------------------------------------------------------------------------
def build_knowledge_graph(extractions: list) -> nx.Graph:
    """
    Build an undirected weighted `nx.Graph` from a list of per-chunk `ChunkExtraction` objects.

    Design choices (Edge et al., 2025, Sec. 3.1.3):
      - Entity names are normalized via `normalize_name()` (uppercase + strip).
      - All unique raw descriptions for an entity/edge are accumulated via exact-string
        set deduplication (no semantic similarity filtering).
      - Duplicate edges are aggregated into a single edge with `weight = occurrence count`
        (`weight += 1` per mention). LLM `strength` is intentionally NOT stored.
      - Self-loops (`src == tgt`) are skipped; dangling edge endpoints are materialized as
        `UNKNOWN` nodes so every node has a uniform attribute schema.
    """
    G = nx.Graph()

    # Auxiliary O(1) lookup sets for exact-string description deduplication during construction.
    node_desc_sets: dict[str, set[str]] = {}
    edge_desc_sets: dict[tuple[str, str], set[str]] = {}

    for chunk_idx, chunk_ext in enumerate(extractions):
        # 1. Aggregate entities
        for ent in chunk_ext.entities:
            name = normalize_name(ent.name)
            if not name:
                continue
            ent_type = normalize_name(ent.entity_type) or "UNKNOWN"

            if name not in G:
                G.add_node(
                    name,
                    entity_type=ent_type,
                    raw_descriptions=[],
                    description="",
                    mention_count=0,
                    source_chunks=[],
                )
                node_desc_sets[name] = set()

            node_data = G.nodes[name]
            if node_data["entity_type"] == "UNKNOWN" and ent_type != "UNKNOWN":
                node_data["entity_type"] = ent_type

            node_data["mention_count"] += 1
            if chunk_idx not in node_data["source_chunks"]:
                node_data["source_chunks"].append(chunk_idx)

            _append_unique_description(
                node_data["raw_descriptions"],
                node_desc_sets[name],
                ent.description,
            )

        # 2. Aggregate relationships (undirected edges, weight = occurrence count)
        for rel in chunk_ext.relationships:
            src = normalize_name(rel.source)
            tgt = normalize_name(rel.target)
            if not src or not tgt or src == tgt:
                continue  # Skip empty endpoints and self-loops

            # Ensure both endpoints exist with complete schema even if LLM missed one in step 1.
            for endpoint in (src, tgt):
                if endpoint not in G:
                    G.add_node(
                        endpoint,
                        entity_type="UNKNOWN",
                        raw_descriptions=[],
                        description="",
                        mention_count=0,
                        source_chunks=[],
                    )
                    node_desc_sets[endpoint] = set()

            edge_key = (src, tgt) if src < tgt else (tgt, src)

            if G.has_edge(src, tgt):
                edge_data = G[src][tgt]
                edge_data["weight"] += 1
                if chunk_idx not in edge_data["source_chunks"]:
                    edge_data["source_chunks"].append(chunk_idx)
                _append_unique_description(
                    edge_data["raw_descriptions"],
                    edge_desc_sets[edge_key],
                    rel.description,
                )
            else:
                desc_list: list[str] = []
                desc_set: set[str] = set()
                _append_unique_description(desc_list, desc_set, rel.description)
                edge_desc_sets[edge_key] = desc_set
                G.add_edge(
                    src,
                    tgt,
                    weight=1,
                    raw_descriptions=desc_list,
                    description="",
                    source_chunks=[chunk_idx],
                )

    # Set initial canonical description for single-description elements (no LLM needed).
    for _, data in G.nodes(data=True):
        if data["raw_descriptions"]:
            data["description"] = data["raw_descriptions"][0]
    for _, _, data in G.edges(data=True):
        if data["raw_descriptions"]:
            data["description"] = data["raw_descriptions"][0]

    return G


# ---------------------------------------------------------------------------
# STEP 2: Single-Pass Canonical Description Summarization (Post-Pass)
# ---------------------------------------------------------------------------
def summarize_descriptions(
    element_name: str,
    element_kind: str,
    descriptions: list[str],
    client=None,
    model: str = OLLAMA_MODEL,
    num_ctx: int = OLLAMA_NUM_CTX,
) -> tuple[str, dict]:
    """
    Merge multiple raw descriptions for a node or edge into one canonical description
    using a single LLM call. Skips the LLM when `len(descriptions) <= 1`.
    """
    if not descriptions:
        return "", {"llm_called": False, "tokens": 0, "over_600_tokens": False}
    if len(descriptions) == 1:
        return descriptions[0], {
            "llm_called": False,
            "tokens": count_tokens(descriptions[0]),
            "over_600_tokens": False,
        }

    descriptions_block = "\n".join(f"- {d}" for d in descriptions)
    tok_count = count_tokens(descriptions_block)
    over_limit = tok_count > LONG_DESCRIPTION_TOKEN_LIMIT
    if over_limit:
        logger.warning(
            "[Lost-in-the-Middle Risk] %s '%s' has %d raw description tokens (> %d). "
            "Summarizing full list for now; see PotentialImprovements.md #2.",
            element_kind,
            element_name,
            tok_count,
            LONG_DESCRIPTION_TOKEN_LIMIT,
        )

    ext = _load_extractor()
    ollama_client = client or ext.build_ollama_client()
    prompt = DESCRIPTION_SUMMARIZE_PROMPT.format(
        element_kind=element_kind,
        element_name=element_name,
        descriptions_block=descriptions_block,
    )
    resp = ext._chat_with_retry(
        ollama_client,
        model=model,
        messages=[{"role": "user", "content": prompt}],
        options=ext._base_options(num_ctx),
    )
    canonical = (resp.message.content or "").strip()
    if not canonical:
        canonical = " ".join(descriptions)

    return canonical, {
        "llm_called": True,
        "tokens": tok_count,
        "over_600_tokens": over_limit,
    }


def summarize_graph_descriptions(
    graph: nx.Graph,
    client=None,
    use_llm: bool = True,
    model: str = OLLAMA_MODEL,
) -> dict:
    """
    Post-pass over the entire graph: for every node and edge with > 1 unique raw
    description, prompt the LLM ONCE to merge them into one canonical `description`.
    """
    t0 = time.perf_counter()
    ext = _load_extractor()
    ollama_client = (client or ext.build_ollama_client()) if use_llm else None

    stats = {
        "nodes_summarized": 0,
        "nodes_skipped_single": 0,
        "edges_summarized": 0,
        "edges_skipped_single": 0,
        "over_600_warnings": [],
        "elapsed_s": 0.0,
    }

    for node, data in graph.nodes(data=True):
        raws = data.get("raw_descriptions", [])
        if len(raws) <= 1 or not use_llm:
            data["description"] = " ".join(raws) if raws else ""
            stats["nodes_skipped_single"] += 1
            continue

        canonical, meta = summarize_descriptions(
            element_name=node,
            element_kind="entity",
            descriptions=raws,
            client=ollama_client,
            model=model,
        )
        data["description"] = canonical
        stats["nodes_summarized"] += 1
        if meta["over_600_tokens"]:
            stats["over_600_warnings"].append({"kind": "entity", "name": node, "tokens": meta["tokens"]})

    for u, v, data in graph.edges(data=True):
        raws = data.get("raw_descriptions", [])
        if len(raws) <= 1 or not use_llm:
            data["description"] = " ".join(raws) if raws else ""
            stats["edges_skipped_single"] += 1
            continue

        edge_label = f"{u} <-> {v}"
        canonical, meta = summarize_descriptions(
            element_name=edge_label,
            element_kind="relationship",
            descriptions=raws,
            client=ollama_client,
            model=model,
        )
        data["description"] = canonical
        stats["edges_summarized"] += 1
        if meta["over_600_tokens"]:
            stats["over_600_warnings"].append({"kind": "relationship", "name": edge_label, "tokens": meta["tokens"]})

    stats["elapsed_s"] = round(time.perf_counter() - t0, 2)
    return stats


# ---------------------------------------------------------------------------
# STEP 3: k-Hop BFS Traversal
# ---------------------------------------------------------------------------
def bfs_subgraph(graph: nx.Graph, start_node: str, max_hops: int = 2) -> list[str]:
    """
    Return all nodes within `max_hops` of `start_node` using BFS (`collections.deque`).
    Time complexity: O(V_sub + E_sub) over the visited k-hop neighborhood.
    """
    start = normalize_name(start_node)
    if start not in graph or max_hops < 0:
        return []

    visited: set[str] = {start}
    order: list[str] = [start]
    queue: deque[tuple[str, int]] = deque([(start, 0)])

    while queue:
        node, depth = queue.popleft()
        if depth >= max_hops:
            continue
        for neighbor in graph.neighbors(node):
            if neighbor not in visited:
                visited.add(neighbor)
                order.append(neighbor)
                queue.append((neighbor, depth + 1))

    return order


# ---------------------------------------------------------------------------
# STEP 4: Hierarchical Leiden Community Detection (Edge et al., 2025, Sec. 3.1.4)
# ---------------------------------------------------------------------------
def _partition_subgraph_leiden(
    subgraph: nx.Graph,
    resolution: float = 1.0,
    seed: int = 42,
) -> tuple[list[list[str]], float, str]:
    """
    Run a single level of weighted Leiden community detection on `subgraph`.
    Requires `igraph` + `leidenalg` (no silent Louvain fallback, since Louvain can
    produce disconnected communities that violate Traag et al., 2019 guarantees).
    Returns (list_of_node_groups, modularity_score, backend_name).
    """
    nodes = sorted(subgraph.nodes())
    if len(nodes) <= 1 or subgraph.number_of_edges() == 0:
        return [nodes], 0.0, "trivial"

    import igraph as ig
    import leidenalg

    node_to_idx = {n: i for i, n in enumerate(nodes)}
    edges = [(node_to_idx[u], node_to_idx[v]) for u, v in subgraph.edges()]
    weights = [float(subgraph[u][v].get("weight", 1.0)) for u, v in subgraph.edges()]

    ig_graph = ig.Graph(n=len(nodes), edges=edges, directed=False)
    if abs(resolution - 1.0) < 1e-9:
        partition = leidenalg.find_partition(
            ig_graph,
            leidenalg.ModularityVertexPartition,
            weights=weights,
            seed=seed,
        )
        modularity = float(partition.quality())
    else:
        partition = leidenalg.find_partition(
            ig_graph,
            leidenalg.RBConfigurationVertexPartition,
            weights=weights,
            resolution_parameter=resolution,
            seed=seed,
        )
        modularity = float(ig_graph.modularity(partition.membership, weights=weights))

    groups = [sorted(nodes[i] for i in members) for members in partition if members]
    # Deterministic ordering: largest communities first, tie-break alphabetically.
    groups.sort(key=lambda g: (-len(g), g[0]))
    return groups, modularity, "leidenalg"


def detect_hierarchical_communities(
    graph: nx.Graph,
    max_cluster_size: int = 10,
    max_levels: int = 3,
    resolution: float = 1.0,
    seed: int = 42,
) -> dict:
    """
    Recursively partition connected nodes of `graph` into a hierarchy of communities
    using Leiden (Edge et al., 2025, Sec. 3.1.4 & Sec. 4.1.2):
      - Degree-0 (isolated) nodes are NOT dropped from `graph`, but segregated into
        `hierarchy["isolated_nodes"]` and excluded from Leiden so they do not form
        useless 1-node communities that waste LLM calls in `05_summarizer.py`.
      - Level 0 (C0): Root-level communities across all connected nodes (`degree > 0`).
      - Level 1..L (C1..CL): Sub-communities recursively detected within each
        community larger than `max_cluster_size` until reaching leaf communities
        that cannot be partitioned further.
      - Every level provides a Mutually Exclusive, Collectively Exhaustive (MECE)
        partition of all connected nodes (leaf communities are projected downward
        to deeper levels, matching Sec. 4.1.2).
      - Also pre-sorts each community's internal edges by `degree(u) + degree(v)`
        descending to directly support Sec. 3.1.5 bottom-up summarization.
    """
    if graph.number_of_nodes() == 0:
        return {
            "backend": "none",
            "num_levels": 0,
            "root_ids": [],
            "isolated_nodes": [],
            "communities": {},
            "levels": {},
        }

    # Segregate degree-0 nodes without dropping them from the graph.
    isolated_nodes = sorted(n for n, deg in graph.degree() if deg == 0)
    connected_nodes = sorted(n for n, deg in graph.degree() if deg > 0)
    for n in isolated_nodes:
        graph.nodes[n]["is_isolated"] = True
    for n in connected_nodes:
        graph.nodes[n]["is_isolated"] = False

    if not connected_nodes:
        return {
            "backend": "none",
            "num_levels": 0,
            "root_ids": [],
            "isolated_nodes": isolated_nodes,
            "communities": {},
            "levels": {},
        }

    communities: dict[str, dict] = {}
    level_counters: dict[int, int] = {}
    backend_used = "trivial"

    def _next_id(level: int) -> str:
        idx = level_counters.get(level, 0)
        level_counters[level] = idx + 1
        return f"C{level}_{idx}"

    def _prioritized_edges(nodes: list[str]) -> list[dict]:
        """Rank internal edges by combined endpoint degree (Edge et al., Sec. 3.1.5)."""
        sub = graph.subgraph(nodes)
        ranked = []
        for u, v, data in sub.edges(data=True):
            combined_deg = graph.degree(u) + graph.degree(v)
            ranked.append(
                {
                    "source": u,
                    "target": v,
                    "weight": data.get("weight", 1),
                    "combined_degree": combined_deg,
                }
            )
        ranked.sort(key=lambda e: (-e["combined_degree"], -e["weight"], e["source"], e["target"]))
        return ranked

    def _recurse(nodes: list[str], level: int, parent_id: str | None) -> list[str]:
        nonlocal backend_used
        sub = graph.subgraph(nodes)
        groups, mod, backend = _partition_subgraph_leiden(sub, resolution=resolution, seed=seed)
        if backend != "trivial":
            backend_used = backend

        # For sub-levels (level > 0), only accept a split if it genuinely divides the parent.
        if level > 0 and len(groups) <= 1:
            return []

        created_ids: list[str] = []
        for group in groups:
            cid = _next_id(level)
            sub_g = graph.subgraph(group)
            record = {
                "community_id": cid,
                "level": level,
                "parent_id": parent_id,
                "children_ids": [],
                "nodes": group,
                "num_nodes": len(group),
                "num_internal_edges": sub_g.number_of_edges(),
                "modularity_of_split": round(mod, 4),
                "is_leaf": True,
                "prioritized_edges": _prioritized_edges(group),
            }
            communities[cid] = record
            created_ids.append(cid)

            # Recursively partition if above max_cluster_size and below max_levels.
            if (
                level + 1 < max_levels
                and len(group) > max_cluster_size
                and sub_g.number_of_edges() > 0
            ):
                child_ids = _recurse(group, level=level + 1, parent_id=cid)
                if child_ids:
                    record["children_ids"] = child_ids
                    record["is_leaf"] = False

        return created_ids

    root_ids = _recurse(connected_nodes, level=0, parent_id=None)
    max_observed_level = max((c["level"] for c in communities.values()), default=0)

    # Build MECE partitions per level by projecting leaf communities downward (Sec. 4.1.2).
    levels: dict[int, dict[str, list[str]]] = {}
    for lvl in range(max_observed_level + 1):
        level_map: dict[str, list[str]] = {}

        def _collect_for_level(cid: str, target_level: int) -> None:
            rec = communities[cid]
            if rec["level"] == target_level or rec["is_leaf"] or not rec["children_ids"]:
                level_map[cid] = rec["nodes"]
            else:
                for child_id in rec["children_ids"]:
                    _collect_for_level(child_id, target_level)

        for rid in root_ids:
            _collect_for_level(rid, lvl)
        levels[lvl] = level_map

        # Stamp node attributes for easy lookup in plotting & downstream summarization.
        for n in isolated_nodes:
            graph.nodes[n][f"community_l{lvl}"] = None
        for cid, members in level_map.items():
            for n in members:
                graph.nodes[n][f"community_l{lvl}"] = cid

    return {
        "backend": backend_used,
        "num_levels": max_observed_level + 1,
        "root_ids": root_ids,
        "isolated_nodes": isolated_nodes,
        "communities": communities,
        "levels": levels,
    }


# ---------------------------------------------------------------------------
# STEP 5: Diagnostics, Persistence & Visualization
# ---------------------------------------------------------------------------
def compute_graph_stats(graph: nx.Graph, hierarchy: dict) -> dict:
    """Compute summary diagnostics useful for debugging & interview discussions."""
    degrees = sorted(graph.degree(), key=lambda x: (-x[1], x[0]))
    weighted_edges = [
        (u, v, d.get("weight", 1))
        for u, v, d in graph.edges(data=True)
        if d.get("weight", 1) > 1
    ]
    weighted_edges.sort(key=lambda x: (-x[2], x[0], x[1]))

    isolated_nodes = hierarchy.get(
        "isolated_nodes",
        sorted(n for n, deg in graph.degree() if deg == 0),
    )
    return {
        "num_nodes": graph.number_of_nodes(),
        "num_connected_nodes": graph.number_of_nodes() - len(isolated_nodes),
        "num_isolated_nodes": len(isolated_nodes),
        "isolated_nodes": isolated_nodes,
        "num_edges": graph.number_of_edges(),
        "density": round(nx.density(graph), 4) if graph.number_of_nodes() > 1 else 0.0,
        "connected_components": nx.number_connected_components(graph) if graph.number_of_nodes() else 0,
        "top_degree_nodes": degrees[:5],
        "repeated_edges": weighted_edges,
        "leiden_backend": hierarchy.get("backend"),
        "num_hierarchy_levels": hierarchy.get("num_levels", 0),
        "communities_per_level": {
            f"C{lvl}": len(part) for lvl, part in hierarchy.get("levels", {}).items()
        },
    }


def save_graph(graph: nx.Graph, hierarchy: dict, filepath: Path) -> Path:
    """Persist the Knowledge Graph and its Leiden community hierarchy to JSON."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stats": compute_graph_stats(graph, hierarchy),
        "graph": nx.node_link_data(graph, edges="links"),
        "hierarchy": hierarchy,
    }
    filepath.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return filepath


def load_graph(filepath: Path) -> tuple[nx.Graph, dict]:
    """Load a previously saved Knowledge Graph and its community hierarchy."""
    payload = json.loads(filepath.read_text(encoding="utf-8"))
    graph = nx.node_link_graph(payload["graph"], edges="links")
    hierarchy = payload["hierarchy"]
    # JSON serializes dict keys as strings; restore integer level indices (0, 1, ...).
    if "levels" in hierarchy:
        hierarchy["levels"] = {int(k): v for k, v in hierarchy["levels"].items()}
    return graph, hierarchy


def _compute_component_aware_layout(graph: nx.Graph, seed: int = 42) -> tuple[dict, list[str], float | None]:
    """
    Lay out each connected component (`degree > 0`) independently so disconnected
    subgraphs and isolated degree-0 nodes never crush the main component in
    `spring_layout`. Places isolated nodes in a separate clean strip below.

    Returns (pos_dict, isolated_nodes, divider_y).
    """
    components = sorted(
        (sorted(c) for c in nx.connected_components(graph) if len(c) > 1),
        key=lambda c: (-len(c), c[0]),
    )
    isolated = sorted(n for n, deg in graph.degree() if deg == 0)

    pos: dict[str, tuple[float, float]] = {}

    if components:
        # Place the largest component on the left, smaller components stacked in a column on the right.
        main_comp = components[0]
        main_sub = graph.subgraph(main_comp)
        main_k = 1.65 / max(1.0, (len(main_comp) ** 0.35))
        main_pos = nx.spring_layout(main_sub, k=main_k, weight="weight", iterations=200, seed=seed)

        # Normalize main component into [-1.0, 1.0] x [-0.85, 0.85]
        xs = [p[0] for p in main_pos.values()]
        ys = [p[1] for p in main_pos.values()]
        span_x = max(xs) - min(xs) or 1.0
        span_y = max(ys) - min(ys) or 1.0
        cx, cy = (max(xs) + min(xs)) / 2.0, (max(ys) + min(ys)) / 2.0
        for n, (x, y) in main_pos.items():
            pos[n] = (((x - cx) / span_x) * 2.1, ((y - cy) / span_y) * 1.6)

        minor_comps = components[1:]
        if minor_comps:
            x_center = 1.95
            y_slots = (
                [0.0]
                if len(minor_comps) == 1
                else [0.75 - i * (1.5 / (len(minor_comps) - 1)) for i in range(len(minor_comps))]
            )
            for comp, y_center in zip(minor_comps, y_slots):
                sub = graph.subgraph(comp)
                if len(comp) == 2:
                    comp_pos = {comp[0]: (-0.30, 0.0), comp[1]: (0.30, 0.0)}
                else:
                    sub_pos = nx.spring_layout(sub, k=1.4, weight="weight", iterations=120, seed=seed)
                    sxs = [p[0] for p in sub_pos.values()]
                    sys_ = [p[1] for p in sub_pos.values()]
                    ssx = max(sxs) - min(sxs) or 1.0
                    ssy = max(sys_) - min(sys_) or 1.0
                    scx, scy = (max(sxs) + min(sxs)) / 2.0, (max(sys_) + min(sys_)) / 2.0
                    comp_pos = {
                        n: (((x - scx) / ssx) * 0.72, ((y - scy) / ssy) * 0.42)
                        for n, (x, y) in sub_pos.items()
                    }
                for n, (x, y) in comp_pos.items():
                    pos[n] = (x_center + x, y_center + y)

    divider_y: float | None = None
    if isolated:
        min_x = min((p[0] for p in pos.values()), default=-1.0)
        max_x = max((p[0] for p in pos.values()), default=1.0)
        min_y = min((p[1] for p in pos.values()), default=0.0)
        divider_y = min_y - 0.38 if pos else 0.15
        iso_y = divider_y - 0.24
        if len(isolated) == 1:
            pos[isolated[0]] = ((min_x + max_x) / 2.0, iso_y)
        else:
            step = (max_x - min_x) / (len(isolated) - 1) if max_x > min_x else 0.7
            for i, n in enumerate(isolated):
                pos[n] = (min_x + i * step, iso_y)

    return pos, isolated, divider_y


def plot_knowledge_graph(
    graph: nx.Graph,
    hierarchy: dict,
    output_path: Path,
    level: int = 0,
    title: str = "Knowledge Graph — Leiden Communities",
) -> Path:
    """
    Visualize the Knowledge Graph (inspired by Edge et al., 2025, Fig. 4):
      - Connected components are laid out independently so nothing crushes the main graph.
      - Isolated degree-0 nodes are shown in a separate strip below a dashed divider.
      - Node color = Leiden community at `level` (slate gray for isolated nodes)
      - Node size  = proportional to node degree
      - Edge width = proportional to edge weight (occurrence count)
      - Edge label = `w=<count>` for repeated edges (`weight > 1`)
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(15, 9.5), facecolor="#0f172a")
    ax.set_facecolor("#0f172a")

    level_map = hierarchy.get("levels", {}).get(level, {})
    comm_ids = sorted(level_map.keys())
    palette = [
        "#38bdf8",  # sky
        "#f97316",  # orange
        "#a78bfa",  # violet
        "#34d399",  # emerald
        "#fb7185",  # rose
        "#facc15",  # amber
        "#2dd4bf",  # teal
        "#e879f9",  # fuchsia
    ]
    comm_color = {cid: palette[i % len(palette)] for i, cid in enumerate(comm_ids)}

    pos, isolated_nodes, divider_y = _compute_component_aware_layout(graph, seed=42)

    node_list = list(graph.nodes())
    node_colors = [
        "#64748b"
        if graph.degree(n) == 0
        else comm_color.get(graph.nodes[n].get(f"community_l{level}"), "#94a3b8")
        for n in node_list
    ]
    node_sizes = [320 if graph.degree(n) == 0 else (450 + 250 * graph.degree(n)) for n in node_list]

    # Subtle dashed divider separating isolated degree-0 nodes from Leiden communities
    if divider_y is not None and pos:
        all_xs = [p[0] for p in pos.values()]
        pad_x = 0.28
        ax.plot(
            [min(all_xs) - pad_x, max(all_xs) + pad_x],
            [divider_y, divider_y],
            linestyle="--",
            color="#475569",
            linewidth=1.2,
            alpha=0.85,
        )
        ax.text(
            min(all_xs) - pad_x,
            divider_y - 0.06,
            f"Isolated Entities (degree = 0, {len(isolated_nodes)} nodes — excluded from Leiden, kept in graph)",
            color="#94a3b8",
            fontsize=8.5,
            va="top",
            ha="left",
            style="italic",
        )

    # Draw edges (width proportional to weight = occurrence count)
    edge_weights = [graph[u][v].get("weight", 1) for u, v in graph.edges()]
    edge_widths = [1.2 + 1.3 * w for w in edge_weights]
    nx.draw_networkx_edges(
        graph,
        pos,
        ax=ax,
        width=edge_widths,
        edge_color="#64748b",
        alpha=0.75,
    )

    # Highlight edge occurrence counts where weight > 1
    edge_labels = {
        (u, v): f"w={d['weight']}"
        for u, v, d in graph.edges(data=True)
        if d.get("weight", 1) > 1
    }
    if edge_labels:
        nx.draw_networkx_edge_labels(
            graph,
            pos,
            edge_labels=edge_labels,
            ax=ax,
            font_size=8.5,
            font_color="#fef08a",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "#1e293b", "edgecolor": "#475569", "alpha": 0.9},
        )

    # Draw nodes with crisp white border
    nx.draw_networkx_nodes(
        graph,
        pos,
        nodelist=node_list,
        node_color=node_colors,
        node_size=node_sizes,
        edgecolors="#f8fafc",
        linewidths=1.4,
        ax=ax,
    )

    # Draw labels slightly offset for readability
    label_pos = {
        n: (x, y - 0.11 if graph.degree(n) == 0 else y + 0.085)
        for n, (x, y) in pos.items()
    }
    nx.draw_networkx_labels(
        graph,
        label_pos,
        ax=ax,
        font_size=7.8,
        font_weight="bold",
        font_color="#f8fafc",
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "#0f172a", "edgecolor": "none", "alpha": 0.78},
    )

    # Legend for communities (+ isolated bucket if present)
    legend_handles = [
        Patch(
            facecolor=comm_color[cid],
            edgecolor="#f8fafc",
            label=f"{cid} ({len(level_map[cid])} nodes)",
        )
        for cid in comm_ids
    ]
    if isolated_nodes:
        legend_handles.append(
            Patch(
                facecolor="#64748b",
                edgecolor="#f8fafc",
                label=f"Isolated ({len(isolated_nodes)} deg=0)",
            )
        )
    if legend_handles:
        leg = ax.legend(
            handles=legend_handles,
            loc="upper right",
            frameon=True,
            facecolor="#1e293b",
            edgecolor="#475569",
            labelcolor="#f8fafc",
            title=f"Leiden Level C{level}",
            title_fontsize=9.5,
            fontsize=8.2,
        )
        leg.get_title().set_color("#e2e8f0")

    ax.margins(0.14)

    stats_subtitle = (
        f"Nodes: {graph.number_of_nodes()} ({len(isolated_nodes)} isolated)  |  "
        f"Edges: {graph.number_of_edges()}  |  Communities (C{level}): {len(comm_ids)}  |  "
        f"Backend: {hierarchy.get('backend')}  |  Node size ∝ degree, Edge width ∝ occurrence count"
    )
    ax.set_title(f"{title}\n{stats_subtitle}", color="#f8fafc", fontsize=12, fontweight="bold", pad=14)
    ax.axis("off")
    plt.tight_layout()
    fig.savefig(output_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path


# ---------------------------------------------------------------------------
# Local Verification Suite
# ---------------------------------------------------------------------------
def _run_verification_tests(use_llm: bool = True) -> tuple[nx.Graph, dict]:
    """
    Run end-to-end local verification:
      1. Multi-chunk synthetic test (5 chunks) verifying normalization, set-dedup,
         self-loop removal, weight=occurrence count, zero `strength` storage,
         single-call LLM canonical summarization, k-hop BFS, and hierarchical Leiden.
      2. Real extraction pipeline test if `output/extractions.json` has extractions.
    """
    ext = _load_extractor()

    # 5 overlapping chunks where GRAPHRAG appears in all 5 chunks with distinct facts + casing drift
    multi_chunk_extractions = [
        ext.ChunkExtraction(
            entities=[
                ext.ExtractedEntity(
                    name="  Microsoft Research ",
                    entity_type="ORGANIZATION",
                    description="Research division that created GraphRAG.",
                ),
                ext.ExtractedEntity(
                    name="GraphRAG",
                    entity_type="TECHNOLOGY",
                    description="Graph-based RAG framework for global sensemaking over private corpora.",
                ),
                ext.ExtractedEntity(
                    name="Darren Edge",
                    entity_type="PERSON",
                    description="Lead author of the GraphRAG paper at Microsoft Research.",
                ),
            ],
            relationships=[
                ext.ExtractedRelationship(
                    source="Microsoft Research",
                    target="GraphRAG",
                    description="Microsoft Research developed GraphRAG.",
                ),
                ext.ExtractedRelationship(
                    source="Darren Edge",
                    target="GraphRAG",
                    description="Darren Edge led the design of GraphRAG.",
                ),
                ext.ExtractedRelationship(
                    source="GraphRAG",
                    target="graphrag",  # Intentional self-loop -> must be dropped
                    description="Self-loop test edge.",
                ),
            ],
        ),
        ext.ChunkExtraction(
            entities=[
                ext.ExtractedEntity(
                    name="graphrag",
                    entity_type="TECHNOLOGY",
                    description="Extracts entity knowledge graphs from 600-token text chunks.",
                ),
                ext.ExtractedEntity(
                    name="Leiden Algorithm",
                    entity_type="TECHNOLOGY",
                    description="Hierarchical community detection algorithm guaranteeing well-connected communities.",
                ),
                ext.ExtractedEntity(
                    name="Knowledge Graph",
                    entity_type="CONCEPT",
                    description="Weighted graph of entities and relationships derived from source text.",
                ),
            ],
            relationships=[
                ext.ExtractedRelationship(
                    source="GRAPHRAG",
                    target="Knowledge Graph",
                    description="GraphRAG constructs a weighted knowledge graph from text chunks.",
                ),
                ext.ExtractedRelationship(
                    source="GraphRAG",
                    target="Leiden Algorithm",
                    description="GraphRAG applies the Leiden Algorithm to partition the knowledge graph.",
                ),
                ext.ExtractedRelationship(
                    source="Leiden Algorithm",
                    target="Knowledge Graph",
                    description="Leiden Algorithm partitions the knowledge graph into hierarchical communities.",
                ),
            ],
        ),
        ext.ChunkExtraction(
            entities=[
                ext.ExtractedEntity(
                    name="GRAPHRAG",
                    entity_type="TECHNOLOGY",
                    description="Generates bottom-up community summaries for each level C0 to C3.",
                ),
                ext.ExtractedEntity(
                    name="GRAPHRAG",
                    entity_type="TECHNOLOGY",
                    # Exact duplicate of chunk 1 description -> must be deduped by set
                    description="Graph-based RAG framework for global sensemaking over private corpora.",
                ),
                ext.ExtractedEntity(
                    name="Community Summaries",
                    entity_type="CONCEPT",
                    description="Report-like LLM summaries generated bottom-up for every graph community.",
                ),
                ext.ExtractedEntity(
                    name="Map-Reduce",
                    entity_type="TECHNOLOGY",
                    description="Parallel query-time strategy that scores partial answers and reduces them into a global answer.",
                ),
            ],
            relationships=[
                ext.ExtractedRelationship(
                    source="MICROSOFT RESEARCH",
                    target="GRAPHRAG",  # 2nd occurrence -> weight becomes 2
                    description="Microsoft Research open-sourced GraphRAG on GitHub.",
                ),
                ext.ExtractedRelationship(
                    source="GraphRAG",
                    target="Community Summaries",
                    description="GraphRAG pre-generates community summaries at indexing time.",
                ),
                ext.ExtractedRelationship(
                    source="GraphRAG",
                    target="Map-Reduce",
                    description="GraphRAG answers global queries using map-reduce over community summaries.",
                ),
                ext.ExtractedRelationship(
                    source="Map-Reduce",
                    target="Community Summaries",
                    description="Map-reduce maps each community summary chunk to a scored partial answer.",
                ),
            ],
        ),
        ext.ChunkExtraction(
            entities=[
                ext.ExtractedEntity(
                    name="GraphRAG",
                    entity_type="TECHNOLOGY",
                    description="Evaluated on 1M-token Podcast transcripts and 1.7M-token News articles datasets.",
                ),
                ext.ExtractedEntity(
                    name="Vector RAG",
                    entity_type="TECHNOLOGY",
                    description="Conventional semantic-search RAG retrieving top-k chunks by embedding similarity.",
                ),
                ext.ExtractedEntity(
                    name="FAISS",
                    entity_type="TECHNOLOGY",
                    description="Library for fast vector similarity search used in Vector RAG baselines.",
                ),
                ext.ExtractedEntity(
                    name="Dense Embeddings",
                    entity_type="TECHNOLOGY",
                    description="Continuous vector representations of text chunks used for semantic retrieval.",
                ),
                ext.ExtractedEntity(
                    name="NumPy",
                    entity_type="TECHNOLOGY",
                    description="Numerical Python library used for exact cosine similarity retrieval on small corpora.",
                ),
            ],
            relationships=[
                ext.ExtractedRelationship(
                    source="GraphRAG",
                    target="Vector RAG",
                    description="GraphRAG achieves 72-83% comprehensiveness win rates over Vector RAG on global queries.",
                ),
                ext.ExtractedRelationship(
                    source="Vector RAG",
                    target="FAISS",
                    description="Vector RAG commonly uses FAISS for nearest-neighbor chunk retrieval.",
                ),
                ext.ExtractedRelationship(
                    source="Vector RAG",
                    target="Dense Embeddings",
                    description="Vector RAG encodes text chunks into dense embeddings.",
                ),
                ext.ExtractedRelationship(
                    source="FAISS",
                    target="Dense Embeddings",
                    description="FAISS indexes dense embeddings for fast inner-product search.",
                ),
                ext.ExtractedRelationship(
                    source="Vector RAG",
                    target="NumPy",
                    description="Small-scale Vector RAG baselines can compute exact cosine similarity in NumPy.",
                ),
            ],
        ),
        ext.ChunkExtraction(
            entities=[
                ext.ExtractedEntity(
                    name="  graphrag  ",
                    entity_type="TECHNOLOGY",
                    description="Root-level C0 summaries cut query tokens by over 97% compared to source text summarization.",
                ),
                ext.ExtractedEntity(
                    name="LLM-as-a-Judge",
                    entity_type="CONCEPT",
                    description="Head-to-head evaluation method comparing comprehensiveness, diversity, empowerment, and directness.",
                ),
                ext.ExtractedEntity(
                    name="Claimify",
                    entity_type="TECHNOLOGY",
                    description="LLM-based method that extracts verifiable atomic factual claims to validate comprehensiveness.",
                ),
            ],
            relationships=[
                ext.ExtractedRelationship(
                    source="MICROSOFT RESEARCH",
                    target="GRAPHRAG",  # 3rd occurrence -> weight becomes 3
                    description="Microsoft Research evaluated GraphRAG using GPT-4-turbo.",
                ),
                ext.ExtractedRelationship(
                    source="Darren Edge",
                    target="GraphRAG",  # 2nd occurrence -> weight becomes 2
                    description="Darren Edge co-authored the GraphRAG evaluation study.",
                ),
                ext.ExtractedRelationship(
                    source="GraphRAG",
                    target="LLM-as-a-Judge",
                    description="GraphRAG was benchmarked against Vector RAG using LLM-as-a-Judge.",
                ),
                ext.ExtractedRelationship(
                    source="LLM-as-a-Judge",
                    target="Claimify",
                    description="Claimify claim-based metrics validated the LLM-as-a-Judge results with 78% alignment.",
                ),
                ext.ExtractedRelationship(
                    source="LLM-as-a-Judge",
                    target="Vector RAG",
                    description="LLM-as-a-Judge compared GraphRAG answers head-to-head against Vector RAG.",
                ),
            ],
        ),
    ]

    print("=" * 72)
    print("TEST 1: 5-Chunk Graph Construction + LLM Canonical Merge + Hierarchical Leiden")
    print("=" * 72)

    G = build_knowledge_graph(multi_chunk_extractions)

    # Assertions on Step 1
    assert "GRAPHRAG" in G and "graphrag" not in G, "Entity normalization failed!"
    assert not G.has_edge("GRAPHRAG", "GRAPHRAG"), "Self-loop was not removed!"
    assert G.nodes["GRAPHRAG"]["mention_count"] == 6, (
        f"Expected 6 mentions of GRAPHRAG, got {G.nodes['GRAPHRAG']['mention_count']}"
    )
    assert len(G.nodes["GRAPHRAG"]["raw_descriptions"]) == 5, (
        f"Expected 5 unique raw descriptions (exact dup removed), got {len(G.nodes['GRAPHRAG']['raw_descriptions'])}"
    )
    assert G["MICROSOFT RESEARCH"]["GRAPHRAG"]["weight"] == 3, "Edge weight should equal occurrence count (3)!"
    assert G["DARREN EDGE"]["GRAPHRAG"]["weight"] == 2, "Edge weight should equal occurrence count (2)!"
    for _, _, edata in G.edges(data=True):
        assert "strength" not in edata, "LLM strength metric must NOT be stored!"

    print("[PASS] Normalization, exact-string set dedup, self-loop removal, weight=occurrence count, no strength stored.")

    # Step 2: Canonical LLM Summarization (1 call per multi-description node/edge)
    summ_stats = summarize_graph_descriptions(G, use_llm=use_llm)
    print(f"[PASS] Canonical summarization stats: {summ_stats}")
    print(f"       GRAPHRAG canonical description:\n       -> {G.nodes['GRAPHRAG']['description']}")
    print(
        f"       MICROSOFT RESEARCH <-> GRAPHRAG (w={G['MICROSOFT RESEARCH']['GRAPHRAG']['weight']}):\n"
        f"       -> {G['MICROSOFT RESEARCH']['GRAPHRAG']['description']}"
    )

    # Step 3: Verify k-hop BFS against NetworkX ground truth
    for hops in (1, 2):
        bfs_nodes = set(bfs_subgraph(G, "  faiss ", max_hops=hops))
        nx_truth = set(nx.single_source_shortest_path_length(G, "FAISS", cutoff=hops).keys())
        assert bfs_nodes == nx_truth, f"BFS {hops}-hop mismatch: {bfs_nodes} vs {nx_truth}"
    assert bfs_subgraph(G, "NON_EXISTENT_NODE", max_hops=2) == []
    print(f"[PASS] k-hop BFS verified against NetworkX (1-hop from FAISS: {bfs_subgraph(G, 'faiss', 1)})")

    # Step 4: Hierarchical Leiden Community Detection
    hierarchy = detect_hierarchical_communities(G, max_cluster_size=4, max_levels=3, seed=42)
    all_nodes = set(G.nodes())
    for lvl, part in hierarchy["levels"].items():
        seen: list[str] = []
        for members in part.values():
            seen.extend(members)
        assert len(seen) == len(set(seen)), f"Level C{lvl} has overlapping communities!"
        assert set(seen) == all_nodes, f"Level C{lvl} is not collectively exhaustive!"

    print(
        f"[PASS] Hierarchical Leiden ({hierarchy['backend']}) MECE partitions verified across "
        f"{hierarchy['num_levels']} levels:"
    )
    for lvl, part in hierarchy["levels"].items():
        print(f"       Level C{lvl} ({len(part)} communities):")
        for cid, members in part.items():
            rec = hierarchy["communities"][cid]
            tag = "leaf" if rec["is_leaf"] else f"parent->{rec['children_ids']}"
            print(f"         - {cid} [{tag}] ({len(members)} nodes): {members}")

    # Step 5: Persistence & Plot
    graph_json = save_graph(G, hierarchy, OUTPUT_DIR / "knowledge_graph.json")
    loaded_G, loaded_H = load_graph(graph_json)
    assert loaded_G.number_of_nodes() == G.number_of_nodes()
    assert loaded_G.number_of_edges() == G.number_of_edges()
    assert loaded_H["num_levels"] == hierarchy["num_levels"]
    print(f"[PASS] Saved and reloaded graph JSON: {graph_json}")

    plot_path = plot_knowledge_graph(
        G,
        hierarchy,
        OUTPUT_DIR / "knowledge_graph.png",
        level=0,
        title="GraphRAG Knowledge Graph (5-Chunk Pipeline — Leiden C0)",
    )
    print(f"[PASS] Saved graph visualization: {plot_path}")
    print("\nGraph Stats:", json.dumps(compute_graph_stats(G, hierarchy), indent=2))
    return G, hierarchy


def run_from_extractions_file(
    extractions_path: Path = OUTPUT_DIR / "extractions.json",
    graph_json_path: Path = OUTPUT_DIR / "knowledge_graph.json",
    plot_path: Path = OUTPUT_DIR / "knowledge_graph.png",
    use_llm: bool = True,
    max_cluster_size: int = 10,
    max_levels: int = 3,
    resolution: float = 1.0,
    seed: int = 42,
) -> tuple[nx.Graph, dict, dict]:
    """
    Full real-data pipeline: load per-chunk extractions -> build KG -> summarize
    multi-description nodes/edges via LLM -> run hierarchical Leiden -> save & plot.
    """
    chunk_extractions = load_chunk_extractions(extractions_path)
    G = build_knowledge_graph(chunk_extractions)
    summ_stats = summarize_graph_descriptions(G, use_llm=use_llm)
    hierarchy = detect_hierarchical_communities(
        G,
        max_cluster_size=max_cluster_size,
        max_levels=max_levels,
        resolution=resolution,
        seed=seed,
    )
    save_graph(G, hierarchy, graph_json_path)
    plot_knowledge_graph(
        G,
        hierarchy,
        plot_path,
        level=0,
        title="GraphRAG Knowledge Graph (Real Multi-Chunk Extraction — Leiden C0)",
    )
    return G, hierarchy, summ_stats


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    extractions_file = OUTPUT_DIR / "extractions.json"
    if extractions_file.exists():
        print("=" * 72)
        print(f"RUNNING REAL PIPELINE ON: {extractions_file}")
        print("=" * 72)
        G, hierarchy, summ_stats = run_from_extractions_file(extractions_file, use_llm=True)
        stats = compute_graph_stats(G, hierarchy)
        print("Summarization stats:", summ_stats)
        print("Graph stats:", json.dumps(stats, indent=2))
        print("\nMulti-mention nodes (mention_count > 1):")
        for n, d in sorted(G.nodes(data=True), key=lambda x: (-x[1].get("mention_count", 0), x[0])):
            if d.get("mention_count", 0) > 1:
                print(f"  - {n} (mentions={d['mention_count']}, raw_descs={len(d['raw_descriptions'])}): {d['description']}")
        print("\nLeiden Hierarchy:")
        for lvl, part in hierarchy["levels"].items():
            print(f"  Level C{lvl} ({len(part)} communities):")
            for cid, members in part.items():
                rec = hierarchy["communities"][cid]
                tag = "leaf" if rec["is_leaf"] else f"parent->{rec['children_ids']}"
                print(f"    - {cid} [{tag}] ({len(members)} nodes): {members}")
        if hierarchy.get("isolated_nodes"):
            print(
                f"  Isolated (degree = 0, excluded from Leiden, kept in graph): "
                f"{hierarchy['isolated_nodes']}"
            )
    else:
        _run_verification_tests(use_llm=True)
