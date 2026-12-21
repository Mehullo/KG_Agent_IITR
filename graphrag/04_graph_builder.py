"""
Phase 2 — Knowledge Graph Builder & Community Detection
1. Mode 1 (Your Turn — Hand-Code):
   - Part A: build_knowledge_graph() — deduplicate entities, aggregate edge weights & descriptions
   - Part B: bfs_subgraph() — k-hop BFS traversal for local context retrieval
2. Mode 2 (Provided — Delegated):
   - detect_communities() — Leiden wrapper (uses leidenalg/igraph if installed, falls back to
     built-in NetworkX Louvain so you can test immediately while qwen3.5:4b downloads)
   - Mock ChunkExtraction sample data in __main__
"""

from __future__ import annotations

import importlib.util
import sys
from collections import deque
from pathlib import Path

import networkx as nx


def _load_extractor():
    """Import sibling script 03_extractor.py despite the leading digits."""
    path = Path(__file__).resolve().parent / "03_extractor.py"
    spec = importlib.util.spec_from_file_location("extractor_03", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["extractor_03"] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# PART A (Mode 1 — Hand-Code): Entity & Edge Aggregation
# ---------------------------------------------------------------------------
def build_knowledge_graph(extractions: list) -> nx.Graph:
    """
    TODO: Build an undirected weighted nx.Graph from a list of ChunkExtraction objects.

    Rules (mirroring Microsoft GraphRAG):
    1. Normalize entity names with .strip().upper().
    2. If a node already exists:
       - Append new description(s) to node["descriptions"] (avoid duplicates).
       - Keep existing node["entity_type"] if already set.
       Otherwise add the node with entity_type and descriptions=[desc].
    3. For each relationship (src, tgt):
       - Normalize src and tgt with .strip().upper().
       - Skip self-loops (src == tgt).
       - If edge (src, tgt) already exists:
         * Add rel.strength to edge["weight"]
         * Append rel.description to edge["descriptions"] (avoid duplicates)
         Otherwise add the edge with weight=rel.strength and descriptions=[rel.description].
    """
    G = nx.Graph()
    # TODO: Implement entity + relationship aggregation loops here.
    return G


# ---------------------------------------------------------------------------
# PART B (Mode 1 — Hand-Code): k-Hop BFS Traversal
# ---------------------------------------------------------------------------
def bfs_subgraph(graph: nx.Graph, start_node: str, max_hops: int = 2) -> list[str]:
    """
    TODO: Return all nodes within `max_hops` of `start_node` using BFS (deque).
    Normalize start_node with .strip().upper(). Return [] if not in graph.
    """
    start = start_node.strip().upper()
    if start not in graph:
        return []
    # TODO: Implement BFS with a deque storing (node, depth) and a visited set.
    return [start]


# ---------------------------------------------------------------------------
# PART C (Mode 2 — Delegated): Community Detection Wrapper
# ---------------------------------------------------------------------------
def detect_communities(graph: nx.Graph, seed: int = 42) -> dict[int, list[str]]:
    """
    Partition the knowledge graph into communities.
    Uses Leiden (leidenalg + python-igraph) when available, otherwise falls back
    to NetworkX's built-in Louvain algorithm so the pipeline runs without extra deps.
    """
    if graph.number_of_nodes() == 0:
        return {}

    try:
        import igraph as ig
        import leidenalg

        nodes = list(graph.nodes())
        node_to_idx = {n: i for i, n in enumerate(nodes)}
        edges = [(node_to_idx[u], node_to_idx[v]) for u, v in graph.edges()]
        weights = [graph[u][v].get("weight", 1.0) for u, v in graph.edges()]

        ig_graph = ig.Graph(n=len(nodes), edges=edges, directed=False)
        partition = leidenalg.find_partition(
            ig_graph,
            leidenalg.ModularityVertexPartition,
            weights=weights,
            seed=seed,
        )
        return {cid: [nodes[i] for i in members] for cid, members in enumerate(partition)}
    except ImportError:
        communities = nx.community.louvain_communities(graph, weight="weight", seed=seed)
        return {cid: sorted(list(c)) for cid, c in enumerate(communities)}


if __name__ == "__main__":
    ext = _load_extractor()

    # Mock extractions from 2 overlapping chunks so we can test before Ollama finishes downloading
    mock_extractions = [
        ext.ChunkExtraction(
            entities=[
                ext.ExtractedEntity(
                    name="Microsoft Research",
                    entity_type="ORGANIZATION",
                    description="Research division that developed GraphRAG.",
                ),
                ext.ExtractedEntity(
                    name="GraphRAG",
                    entity_type="TECHNOLOGY",
                    description="Graph-based RAG method for global sensemaking.",
                ),
                ext.ExtractedEntity(
                    name="Darren Edge",
                    entity_type="PERSON",
                    description="Lead author of the GraphRAG paper.",
                ),
            ],
            relationships=[
                ext.ExtractedRelationship(
                    source="Microsoft Research",
                    target="GraphRAG",
                    description="Microsoft Research developed GraphRAG.",
                    strength=9,
                ),
                ext.ExtractedRelationship(
                    source="Darren Edge",
                    target="GraphRAG",
                    description="Darren Edge leads the GraphRAG research.",
                    strength=8,
                ),
            ],
        ),
        ext.ChunkExtraction(
            entities=[
                ext.ExtractedEntity(
                    name="graphrag",  # Intentional lowercase duplicate to test normalization
                    entity_type="TECHNOLOGY",
                    description="Uses Leiden communities and bottom-up summaries.",
                ),
                ext.ExtractedEntity(
                    name="Leiden Algorithm",
                    entity_type="CONCEPT",
                    description="Hierarchical community detection algorithm.",
                ),
            ],
            relationships=[
                ext.ExtractedRelationship(
                    source="MICROSOFT RESEARCH",
                    target="GRAPHRAG",  # Duplicate edge across chunks -> weight should become 9 + 7 = 16
                    description="Microsoft Research published the GraphRAG framework.",
                    strength=7,
                ),
                ext.ExtractedRelationship(
                    source="GraphRAG",
                    target="Leiden Algorithm",
                    description="GraphRAG partitions its KG using the Leiden algorithm.",
                    strength=10,
                ),
            ],
        ),
    ]

    G = build_knowledge_graph(mock_extractions)
    print(f"Nodes ({G.number_of_nodes()}): {list(G.nodes())}")
    print(f"Edges ({G.number_of_edges()}):")
    for u, v, data in G.edges(data=True):
        print(f"  {u} <-> {v} | weight={data.get('weight')} | descs={len(data.get('descriptions', []))}")

    print("\nBFS (1 hop from 'graphrag'):", bfs_subgraph(G, "graphrag", max_hops=1))
    print("Communities:", detect_communities(G))
