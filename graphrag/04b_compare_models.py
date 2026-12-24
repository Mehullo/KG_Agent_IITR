"""
Phase 3 — 3-Model Benchmarking Comparison Tool (Mode 2)

Scans isolated per-model output directories:
    output/llama-3.3-70b/<dataset>/
    output/gpt-oss-120b/<dataset>/
    output/qwen-3.8-27b/<dataset>/

Builds a side-by-side comparison table across all 3 models covering:
  - Schema Validity (%)
  - Throughput (chunks/sec)
  - Total Runtime (s)
  - Unique Entities
  - Unique Edges
  - Gleaning Lift (+% Entities / +% Edges)
  - Duplicate-Name Drift Rate (%)
  - Average Node Degree
  - Giant Connected Component (GCC) (%)
  - Leiden Modularity (computed from `knowledge_graph.json` or directly from `extractions.jsonl`)

Exports:
  - output/comparison/<dataset>_3model_comparison.csv
  - output/comparison/<dataset>_3model_comparison.md
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import networkx as nx

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"
DEFAULT_MODELS = ["llama-3.3-70b", "gpt-oss-120b", "qwen-3.8-27b"]

COLUMNS = [
    ("model_slug", "Model"),
    ("status", "Status"),
    ("schema_validity_pct", "Schema Validity (%)"),
    ("throughput_chunks_per_sec", "Throughput (ch/s)"),
    ("total_runtime_s", "Runtime (s)"),
    ("unique_entities", "Unique Entities"),
    ("unique_edges", "Unique Edges"),
    ("gleaning_entity_lift_pct", "Glean Lift Entities (+%)"),
    ("gleaning_rel_lift_pct", "Glean Lift Edges (+%)"),
    ("duplicate_name_drift_rate_pct", "Name Drift (%)"),
    ("avg_degree", "Avg Degree"),
    ("gcc_pct", "GCC (%)"),
    ("leiden_modularity", "Leiden Modularity"),
]


def _norm_name(name: str) -> str:
    return " ".join(name.strip().upper().split())


def _drift_key(name: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "", name.strip().upper())


def _compute_leiden_modularity(graph: nx.Graph) -> float | None:
    """Compute Leiden modularity on the connected subgraph (returns None if unavailable)."""
    non_isolated = [n for n, d in graph.degree() if d > 0]
    if len(non_isolated) < 2:
        return None
    sub = graph.subgraph(non_isolated).copy()
    if sub.number_of_edges() == 0:
        return None
    try:
        import igraph as ig
        import leidenalg

        nodes = list(sub.nodes())
        node_to_idx = {n: i for i, n in enumerate(nodes)}
        edges = [(node_to_idx[u], node_to_idx[v]) for u, v in sub.edges()]
        weights = [float(sub[u][v].get("weight", 1.0)) for u, v in sub.edges()]
        ig_g = ig.Graph(n=len(nodes), edges=edges, directed=False)
        ig_g.es["weight"] = weights
        part = leidenalg.find_partition(
            ig_g,
            leidenalg.ModularityVertexPartition,
            weights="weight",
            seed=42,
        )
        return round(float(part.modularity), 4)
    except Exception:
        return None


def _build_graph_from_jsonl(jsonl_path: Path) -> tuple[nx.Graph, dict[str, Any]]:
    """Build an undirected weighted graph directly from `extractions.jsonl`."""
    g = nx.Graph()
    valid_chunks = 0
    total_chunks = 0
    pass1_e = pass1_r = gleaned_e = gleaned_r = 0
    drift_clusters: dict[str, set[str]] = defaultdict(set)

    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        total_chunks += 1
        if not rec.get("schema_valid", False):
            continue
        valid_chunks += 1
        gs = rec.get("glean_stats") or {}
        pass1_e += int(gs.get("pass1_entities", 0))
        pass1_r += int(gs.get("pass1_rels", 0))
        gleaned_e += int(gs.get("gleaned_entities", 0))
        gleaned_r += int(gs.get("gleaned_rels", 0))

        ext = rec.get("extraction") or {}
        for ent in ext.get("entities") or []:
            name = _norm_name(str(ent.get("name", "")))
            if not name:
                continue
            if not g.has_node(name):
                g.add_node(name)
            dk = _drift_key(name)
            if dk:
                drift_clusters[dk].add(name)

        for rel in ext.get("relationships") or []:
            src = _norm_name(str(rel.get("source", "")))
            tgt = _norm_name(str(rel.get("target", "")))
            if not src or not tgt or src == tgt:
                continue
            if not g.has_node(src):
                g.add_node(src)
            if not g.has_node(tgt):
                g.add_node(tgt)
            if g.has_edge(src, tgt):
                g[src][tgt]["weight"] += 1
            else:
                g.add_edge(src, tgt, weight=1)

    drift_count = sum(len(vs) - 1 for vs in drift_clusters.values() if len(vs) > 1)
    n_nodes = g.number_of_nodes()
    derived = {
        "total_chunks": total_chunks,
        "schema_validity_pct": round(100.0 * valid_chunks / total_chunks, 2) if total_chunks else 0.0,
        "unique_entities": n_nodes,
        "unique_edges": g.number_of_edges(),
        "gleaning_entity_lift_pct": round(100.0 * gleaned_e / pass1_e, 2) if pass1_e else 0.0,
        "gleaning_rel_lift_pct": round(100.0 * gleaned_r / pass1_r, 2) if pass1_r else 0.0,
        "duplicate_name_drift_rate_pct": round(100.0 * drift_count / n_nodes, 2) if n_nodes else 0.0,
    }
    return g, derived


def _graph_topology_metrics(g: nx.Graph) -> tuple[float | None, float | None, float | None]:
    """Return `(avg_degree, gcc_pct, leiden_modularity)` for a graph."""
    n = g.number_of_nodes()
    if n == 0:
        return 0.0, 0.0, None
    avg_degree = round((2.0 * g.number_of_edges()) / n, 3)
    largest_cc = max((len(c) for c in nx.connected_components(g)), default=0)
    gcc_pct = round(100.0 * largest_cc / n, 2)
    modularity = _compute_leiden_modularity(g)
    return avg_degree, gcc_pct, modularity


def _load_graph_from_json(kg_path: Path) -> nx.Graph:
    payload = json.loads(kg_path.read_text(encoding="utf-8"))
    graph_data = payload.get("graph", payload)
    return nx.node_link_graph(graph_data)


def summarize_model_dir(model_slug: str, dataset: str, output_root: Path = OUTPUT_DIR) -> dict[str, Any]:
    """Gather metrics for one model slug inside `output/<model_slug>/<dataset>/`."""
    run_dir = output_root / model_slug / dataset
    row: dict[str, Any] = {key: None for key, _ in COLUMNS}
    row["model_slug"] = model_slug

    if not run_dir.exists():
        row["status"] = "missing"
        return row

    metrics_path = run_dir / "run_metrics.json"
    pilot_path = run_dir / "pilot_report.json"
    jsonl_path = run_dir / "extractions.jsonl"
    kg_path = run_dir / "knowledge_graph.json"

    metrics: dict[str, Any] = {}
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    elif pilot_path.exists():
        metrics = json.loads(pilot_path.read_text(encoding="utf-8"))

    graph: nx.Graph | None = None
    derived: dict[str, Any] = {}
    if jsonl_path.exists():
        graph, derived = _build_graph_from_jsonl(jsonl_path)
    if kg_path.exists():
        graph = _load_graph_from_json(kg_path)

    if not metrics and not derived:
        row["status"] = "empty"
        return row

    row["status"] = "ok"
    for field in [
        "schema_validity_pct",
        "throughput_chunks_per_sec",
        "total_runtime_s",
        "unique_entities",
        "unique_edges",
        "gleaning_entity_lift_pct",
        "gleaning_rel_lift_pct",
        "duplicate_name_drift_rate_pct",
    ]:
        row[field] = metrics.get(field, derived.get(field))

    if graph is not None:
        avg_deg, gcc_pct, modularity = _graph_topology_metrics(graph)
        row["avg_degree"] = avg_deg
        row["gcc_pct"] = gcc_pct
        row["leiden_modularity"] = modularity

    return row


def _format_cell(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.2f}" if abs(value) >= 1.0 or value == 0.0 else f"{value:.4f}"
    return str(value)


def render_markdown_table(rows: list[dict[str, Any]], dataset: str) -> str:
    headers = [label for _, label in COLUMNS]
    lines = [
        f"# 3-Model GraphRAG Benchmark Comparison — `{dataset}`",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        vals = [_format_cell(row.get(key)) for key, _ in COLUMNS]
        lines.append("| " + " | ".join(vals) + " |")
    lines.append("")
    return "\n".join(lines)


def write_comparison_outputs(
    rows: list[dict[str, Any]],
    dataset: str,
    comparison_dir: Path,
) -> tuple[Path, Path]:
    comparison_dir.mkdir(parents=True, exist_ok=True)
    csv_path = comparison_dir / f"{dataset}_3model_comparison.csv"
    md_path = comparison_dir / f"{dataset}_3model_comparison.md"

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([key for key, _ in COLUMNS])
        for row in rows:
            writer.writerow([row.get(key) for key, _ in COLUMNS])

    md_text = render_markdown_table(rows, dataset)
    md_path.write_text(md_text, encoding="utf-8")
    return csv_path, md_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare isolated 3-model GraphRAG benchmark outputs side-by-side."
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Dataset slug inside each model folder (e.g. podcasts, multihop_rag, sample).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="Model slugs to compare (default: llama-3.3-70b gpt-oss-120b qwen-3.8-27b).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR / "comparison",
        help="Directory for comparison CSV/Markdown exports (default: output/comparison).",
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=OUTPUT_DIR,
        help="Root output directory containing per-model folders (default: output/).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = [
        summarize_model_dir(model_slug, args.dataset, output_root=args.runs_root)
        for model_slug in args.models
    ]
    csv_path, md_path = write_comparison_outputs(rows, args.dataset, args.output_dir)
    print(render_markdown_table(rows, args.dataset))
    print(f"Saved CSV      : {csv_path}")
    print(f"Saved Markdown : {md_path}")


if __name__ == "__main__":
    main()
