"""
Detailed Entity Rendering & Extraction Audit Report Generator (Mode 2)

Reads `output/<model_slug>/<dataset>/extractions.jsonl` and generates a clean
Markdown audit report (`entity_audit.md`) covering:
  - Schema validity, throughput, runtime, Pass 1 vs gleaning lift
  - Entity type distribution & non-standard type flags
  - Confidence & strength calibration distributions
  - Formatting, pronoun, bare-year, dangling-endpoint & duplicate-name drift audit
  - Description length quality stats
  - Gleaning `P_yes` gate distribution
  - Concrete rendered entity & relationship samples
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

STANDARD_TYPES = {
    "ORGANIZATION",
    "PERSON",
    "TECHNOLOGY",
    "PRODUCT",
    "WORK",
    "CONCEPT",
    "LOCATION",
    "EVENT",
    "METRIC",
}
PRONOUNS = {"I", "ME", "MY", "WE", "US", "OUR", "YOU", "YOUR", "HE", "HIM", "SHE", "HER", "THEY", "THEM"}
BARE_YEAR_RE = re.compile(r"^(19|20)\d{2}$")


def _norm(s: str) -> str:
    return " ".join(s.strip().upper().split())


def _drift_key(s: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "", s.strip().upper())


def _pct(num: int, den: int) -> str:
    return f"{(100.0 * num / den):.2f}%" if den else "0.00%"


def _quantile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


def audit_run_dir(run_dir: Path, model_slug: str, dataset: str) -> Path:
    jsonl_path = run_dir / "extractions.jsonl"
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Missing {jsonl_path}")

    records = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    total_chunks = len(records)
    valid = [r for r in records if r.get("schema_valid", False)]

    type_counts: Counter[str] = Counter()
    ent_confs: list[float] = []
    rel_confs: list[float] = []
    rel_strengths: Counter[int] = Counter()
    ent_words: list[int] = []
    rel_words: list[int] = []
    p_yes_vals: list[float] = []
    glean_triggered = 0

    pass1_e = pass1_r = gleaned_e = gleaned_r = 0
    dropped_e = dropped_r = 0
    dangling_edges = 0
    self_loops = 0
    non_upper = 0
    pronoun_hits: Counter[str] = Counter()
    bare_year_hits: Counter[str] = Counter()
    drift_clusters: dict[str, set[str]] = defaultdict(set)
    unique_entities: set[str] = set()
    unique_edges: set[tuple[str, str]] = set()
    sample_entities: list[dict[str, Any]] = []
    sample_rels: list[dict[str, Any]] = []

    for rec in valid:
        gs = rec.get("glean_stats") or {}
        pass1_e += int(gs.get("pass1_entities", 0))
        pass1_r += int(gs.get("pass1_rels", 0))
        gleaned_e += int(gs.get("gleaned_entities", 0))
        gleaned_r += int(gs.get("gleaned_rels", 0))
        dropped_e += int(gs.get("dropped_low_conf_entities", 0))
        dropped_r += int(gs.get("dropped_low_conf_rels", 0))
        for gc in gs.get("glean_checks") or []:
            if gc.get("should_glean"):
                glean_triggered += 1
            if gc.get("p_yes") is not None:
                p_yes_vals.append(float(gc["p_yes"]))

        ext = rec.get("extraction") or {}
        chunk_ents = ext.get("entities") or []
        chunk_rels = ext.get("relationships") or []
        chunk_ent_names = set()

        for ent in chunk_ents:
            raw_name = str(ent.get("name", ""))
            norm = _norm(raw_name)
            etype = str(ent.get("entity_type", "")).strip().upper()
            conf = float(ent.get("confidence", 1.0))
            desc = str(ent.get("description", "")).strip()

            type_counts[etype] += 1
            ent_confs.append(conf)
            ent_words.append(len(desc.split()))
            if raw_name != raw_name.upper():
                non_upper += 1
            if norm in PRONOUNS:
                pronoun_hits[norm] += 1
            if BARE_YEAR_RE.match(norm):
                bare_year_hits[norm] += 1
            if norm:
                chunk_ent_names.add(norm)
                unique_entities.add(norm)
                dk = _drift_key(norm)
                if dk:
                    drift_clusters[dk].add(norm)
            if len(sample_entities) < 6:
                sample_entities.append({"chunk_id": rec.get("chunk_id"), "name": raw_name, "type": etype, "conf": conf, "desc": desc})

        for rel in chunk_rels:
            src = _norm(str(rel.get("source", "")))
            tgt = _norm(str(rel.get("target", "")))
            conf = float(rel.get("confidence", 1.0))
            strength = int(rel.get("strength", 0))
            desc = str(rel.get("description", "")).strip()

            rel_confs.append(conf)
            rel_strengths[strength] += 1
            rel_words.append(len(desc.split()))
            if src == tgt:
                self_loops += 1
            if src not in chunk_ent_names or tgt not in chunk_ent_names:
                dangling_edges += 1
            if src and tgt and src != tgt:
                edge = (src, tgt) if src < tgt else (tgt, src)
                unique_edges.add(edge)
            if len(sample_rels) < 6:
                sample_rels.append({"chunk_id": rec.get("chunk_id"), "src": src, "tgt": tgt, "str": strength, "conf": conf, "desc": desc})

    drift_pairs = sorted([sorted(vs) for vs in drift_clusters.values() if len(vs) > 1])
    drift_count = sum(len(vs) - 1 for vs in drift_pairs)
    metrics_path = run_dir / "run_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}

    non_standard = {k: v for k, v in type_counts.items() if k not in STANDARD_TYPES}
    lines = [
        f"# Entity Rendering Audit — `{model_slug}` / `{dataset}`",
        "",
        "## Summary",
        f"- **Chunks:** `{len(valid)}/{total_chunks}` valid (`{_pct(len(valid), total_chunks)}`)",
        f"- **Runtime / Throughput:** `{metrics.get('total_runtime_s', '—')}s` | `{metrics.get('throughput_chunks_per_sec', '—')} ch/s` | avg latency `{metrics.get('avg_latency_s', '—')}s`",
        f"- **Pass 1 → Gleaned:** Entities `{pass1_e}` → `+{gleaned_e}` (`+{_pct(gleaned_e, pass1_e)}`) | Edges `{pass1_r}` → `+{gleaned_r}` (`+{_pct(gleaned_r, pass1_r)}`)",
        f"- **Filtered (`< thresh`):** `{dropped_e}` entities / `{dropped_r}` edges",
        f"- **Unique Entities / Edges:** `{len(unique_entities)}` / `{len(unique_edges)}`",
        f"- **Gleaning Gate Triggered:** `{glean_triggered}/{len(valid)}` (`{_pct(glean_triggered, len(valid))}`)"
        + (f" | `P_yes` med `{_quantile(p_yes_vals, 0.5):.4f}`, mean `{sum(p_yes_vals)/len(p_yes_vals):.4f}`" if p_yes_vals else ""),
        "",
        "## Entity Type Distribution",
        "| Type | Count | Share | Standard? |",
        "| --- | ---: | ---: | :---: |",
    ]
    total_e = sum(type_counts.values())
    for etype, cnt in type_counts.most_common():
        lines.append(f"| `{etype}` | {cnt} | {_pct(cnt, total_e)} | {'✅' if etype in STANDARD_TYPES else '⚠️'} |")

    lines.extend([
        "",
        "## Hygiene & Drift Audit",
        f"- **Duplicate-Name Drift Count:** `{drift_count}` (`{_pct(drift_count, len(unique_entities))}`)",
        f"- **Pronoun Entities (`I/WE/YOU/...`):** `{sum(pronoun_hits.values())}` {dict(pronoun_hits) if pronoun_hits else ''}",
        f"- **Bare-Year Entities (`19xx/20xx`):** `{sum(bare_year_hits.values())}` {dict(bare_year_hits) if bare_year_hits else ''}",
        f"- **Non-UPPERCASE Names:** `{non_upper}`",
        f"- **Dangling Edge Endpoints:** `{dangling_edges}/{len(rel_confs)}` (`{_pct(dangling_edges, len(rel_confs))}`)",
        f"- **Self-Loops:** `{self_loops}`",
        f"- **Non-Standard Types:** `{non_standard or 'None'}`",
    ])
    if drift_pairs:
        lines.append(f"- **Drift Pairs:** " + ", ".join(" ~ ".join(p) for p in drift_pairs[:25]))

    lines.extend([
        "",
        "## Confidence, Strength & Description Quality",
        f"- **Entity Confidence:** min `{min(ent_confs, default=0):.2f}` | med `{_quantile(ent_confs, 0.5):.2f}` | mean `{(sum(ent_confs)/len(ent_confs) if ent_confs else 0):.3f}` | exact `1.0`: `{sum(1 for c in ent_confs if c == 1.0)}` (`{_pct(sum(1 for c in ent_confs if c == 1.0), len(ent_confs))}`)",
        f"- **Relationship Confidence:** min `{min(rel_confs, default=0):.2f}` | med `{_quantile(rel_confs, 0.5):.2f}` | mean `{(sum(rel_confs)/len(rel_confs) if rel_confs else 0):.3f}` | exact `1.0`: `{sum(1 for c in rel_confs if c == 1.0)}` (`{_pct(sum(1 for c in rel_confs if c == 1.0), len(rel_confs))}`)",
        f"- **Entity Desc Words:** min `{min(ent_words, default=0)}` | avg `{(sum(ent_words)/len(ent_words) if ent_words else 0):.1f}` | max `{max(ent_words, default=0)}` | `<5 words`: `{sum(1 for w in ent_words if w < 5)}`",
        f"- **Relationship Desc Words:** min `{min(rel_words, default=0)}` | avg `{(sum(rel_words)/len(rel_words) if rel_words else 0):.1f}` | max `{max(rel_words, default=0)}` | `<5 words`: `{sum(1 for w in rel_words if w < 5)}`",
        "",
        "## Sample Rendered Entities",
    ])
    for item in sample_entities:
        lines.append(f"- `{item['name']}` | `{item['type']}` | conf=`{item['conf']}` — {item['desc']}")
    lines.append("")
    lines.append("## Sample Rendered Relationships")
    for item in sample_rels:
        lines.append(f"- `{item['src']}` → `{item['tgt']}` | str=`{item['str']}` | conf=`{item['conf']}` — {item['desc']}")
    lines.append("")

    out_path = run_dir / "entity_audit.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate detailed entity_audit.md from extractions.jsonl.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--models", nargs="+", default=["llama-3.3-70b", "gpt-oss-120b", "qwen-3.8-27b"])
    parser.add_argument("--runs-root", type=Path, default=Path(__file__).resolve().parent.parent / "output")
    args = parser.parse_args()

    for slug in args.models:
        run_dir = args.runs_root / slug / args.dataset
        if (run_dir / "extractions.jsonl").exists():
            out = audit_run_dir(run_dir, slug, args.dataset)
            print(f"[AUDIT WRITTEN] {out}")
        else:
            print(f"[SKIP] No extractions.jsonl at {run_dir}")


if __name__ == "__main__":
    main()
