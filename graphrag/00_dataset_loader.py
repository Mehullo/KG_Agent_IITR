"""
Phase 2 — Dataset Loader & Normalizer (Mode 2)

Downloads and normalizes BOTH Microsoft GraphRAG paper corpora (Edge et al., 2025, Sec. 4.1.1)
into a uniform JSONL schema saved under `data/`:

    {"doc_id": "...", "title": "...", "text": "...", "source": "..."}

Datasets:
  1. MultiHop-RAG News Articles (`yixuantt/MultiHopRAG` on Hugging Face)
     - `corpus` subset -> `data/multihop_rag_corpus.jsonl`
     - `MultiHopRAG` queries subset -> `data/multihop_rag_queries.jsonl`
  2. Behind the Tech (Kevin Scott) Podcast Transcripts
     - Official Microsoft benchmark repo: `microsoft/graphrag-benchmarking-datasets`
     - Extracts `kevin_scott_podcasts` archive -> `data/podcasts_corpus.jsonl`

Deterministic Sampling:
  Use `--sample-fraction 0.05` (with fixed `--seed 42`) to materialize the exact same
  5% pilot slice for all models (`data/<dataset>_corpus_p5.jsonl`).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import tarfile
import zipfile
from pathlib import Path
from typing import Iterable

import requests

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PODCASTS_REPO_ZIP_URL = (
    "https://github.com/microsoft/graphrag-benchmarking-datasets/archive/refs/heads/main.zip"
)
PODCASTS_ALT_ZIP_URLS = [
    "https://github.com/microsoft/graphrag-benchmarking-datasets/archive/refs/heads/master.zip",
]
MULTIHOP_HF_ID = "yixuantt/MultiHopRAG"


def _clean_text(text: str) -> str:
    """Normalize line endings and strip leading/trailing whitespace."""
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def _stable_id(prefix: str, key: str) -> str:
    """Generate a deterministic short ID from a string key."""
    digest = hashlib.sha1(key.encode("utf-8", errors="ignore")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def _write_jsonl(records: Iterable[dict], path: Path) -> int:
    """Write records to a UTF-8 JSONL file and return the record count."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            count += 1
    return count


def _sample_records(records: list[dict], sample_fraction: float, seed: int) -> list[dict]:
    """Deterministically sample records sorted by `doc_id` so every model sees the same slice."""
    if not (0.0 < sample_fraction <= 1.0):
        raise ValueError(f"--sample-fraction must be in (0.0, 1.0], got {sample_fraction}")
    if sample_fraction == 1.0:
        return records
    ordered = sorted(records, key=lambda r: str(r.get("doc_id", "")))
    k = max(1, int(round(len(ordered) * sample_fraction)))
    rng = random.Random(seed)
    chosen_indices = set(rng.sample(range(len(ordered)), min(k, len(ordered))))
    return [rec for idx, rec in enumerate(ordered) if idx in chosen_indices]


def _sample_suffix(sample_fraction: float) -> str:
    pct = sample_fraction * 100.0
    if pct.is_integer():
        return f"_p{int(pct)}"
    return f"_p{pct:g}".replace(".", "d")


def load_multihop_rag(
    output_dir: Path = DATA_DIR,
    sample_fraction: float = 1.0,
    seed: int = 42,
    force: bool = False,
) -> tuple[Path, Path]:
    """
    Download and normalize `yixuantt/MultiHopRAG`:
      - `corpus` config -> `multihop_rag_corpus.jsonl`
      - `MultiHopRAG` config -> `multihop_rag_queries.jsonl`
    """
    from datasets import load_dataset

    output_dir.mkdir(parents=True, exist_ok=True)
    corpus_full_path = output_dir / "multihop_rag_corpus.jsonl"
    queries_path = output_dir / "multihop_rag_queries.jsonl"

    if corpus_full_path.exists() and not force:
        print(f"[MultiHop-RAG] Reusing existing corpus: {corpus_full_path}")
        corpus_records = [
            json.loads(line)
            for line in corpus_full_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        print(f"[MultiHop-RAG] Downloading '{MULTIHOP_HF_ID}' (subset='corpus')...")
        ds_corpus = load_dataset(MULTIHOP_HF_ID, "corpus")
        split_name = "train" if "train" in ds_corpus else next(iter(ds_corpus.keys()))
        corpus_records = []
        for idx, row in enumerate(ds_corpus[split_name]):
            title = _clean_text(str(row.get("title") or f"Article {idx}"))
            text = _clean_text(
                str(row.get("body") or row.get("text") or row.get("content") or "")
            )
            if not text:
                continue
            raw_key = str(row.get("url") or row.get("doc_id") or f"{title}:{idx}")
            doc_id = _stable_id("mhrag", raw_key)
            rec = {
                "doc_id": doc_id,
                "title": title,
                "text": text,
                "source": "multihop_rag",
            }
            if row.get("url"):
                rec["url"] = str(row["url"])
            if row.get("category"):
                rec["category"] = str(row["category"])
            if row.get("published_at"):
                rec["published_at"] = str(row["published_at"])
            corpus_records.append(rec)

        n_written = _write_jsonl(corpus_records, corpus_full_path)
        total_words = sum(len(r["text"].split()) for r in corpus_records)
        print(
            f"[MultiHop-RAG] Saved {n_written} articles ({total_words:,} words) -> {corpus_full_path}"
        )

    # Queries subset (saved separately for downstream evaluation)
    if queries_path.exists() and not force:
        print(f"[MultiHop-RAG] Reusing existing queries: {queries_path}")
    else:
        print(f"[MultiHop-RAG] Downloading '{MULTIHOP_HF_ID}' (subset='MultiHopRAG')...")
        ds_queries = load_dataset(MULTIHOP_HF_ID, "MultiHopRAG")
        split_name = "train" if "train" in ds_queries else next(iter(ds_queries.keys()))
        query_records = []
        for idx, row in enumerate(ds_queries[split_name]):
            query_records.append(
                {
                    "query_id": f"mhrag_q_{idx:05d}",
                    "query": _clean_text(str(row.get("query") or "")),
                    "answer": _clean_text(str(row.get("answer") or "")),
                    "question_type": str(row.get("question_type") or ""),
                    "evidence_list": row.get("evidence_list") or [],
                    "source": "multihop_rag",
                }
            )
        n_q = _write_jsonl(query_records, queries_path)
        print(f"[MultiHop-RAG] Saved {n_q} queries -> {queries_path}")

    # Deterministic sample slice when sample_fraction < 1.0
    if sample_fraction < 1.0:
        sampled = _sample_records(corpus_records, sample_fraction, seed)
        sample_path = output_dir / f"multihop_rag_corpus{_sample_suffix(sample_fraction)}.jsonl"
        n_s = _write_jsonl(sampled, sample_path)
        print(
            f"[MultiHop-RAG] Deterministic pilot slice (fraction={sample_fraction}, seed={seed}): "
            f"{n_s}/{len(corpus_records)} docs -> {sample_path}"
        )
        return sample_path, queries_path

    return corpus_full_path, queries_path


def _extract_text_files_from_tar(raw_bytes: bytes, dest_dir: Path) -> list[Path]:
    """Extract readable transcript files from a .tar / .tar.gz / .tgz archive."""
    extracted: list[Path] = []
    with tarfile.open(fileobj=io.BytesIO(raw_bytes), mode="r:*") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            member_path = Path(member.name)
            if member_path.suffix.lower() not in {".txt", ".md", ".json", ".jsonl"}:
                continue
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            out_path = dest_dir / member_path.name
            out_path.write_bytes(fobj.read())
            extracted.append(out_path)
    return extracted


def _extract_text_files_from_zip(raw_bytes: bytes, dest_dir: Path) -> list[Path]:
    """Extract readable transcript files from a nested .zip archive."""
    extracted: list[Path] = []
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        for name in zf.namelist():
            if name.endswith("/"):
                continue
            p = Path(name)
            if p.suffix.lower() not in {".txt", ".md", ".json", ".jsonl"}:
                continue
            out_path = dest_dir / p.name
            out_path.write_bytes(zf.read(name))
            extracted.append(out_path)
    return extracted


def _parse_transcript_file(path: Path) -> list[dict]:
    """Parse a single .txt/.md/.json/.jsonl podcast transcript into normalized doc records."""
    suffix = path.suffix.lower()
    content = path.read_text(encoding="utf-8", errors="replace")

    if suffix == ".jsonl":
        docs = []
        for line_idx, line in enumerate(content.splitlines()):
            if not line.strip():
                continue
            obj = json.loads(line)
            text = _clean_text(str(obj.get("text") or obj.get("transcript") or obj.get("body") or ""))
            if not text:
                continue
            title = _clean_text(str(obj.get("title") or f"{path.stem} #{line_idx}"))
            doc_id = str(obj.get("doc_id") or _stable_id("btt", f"{path.name}:{line_idx}"))
            docs.append({"doc_id": doc_id, "title": title, "text": text, "source": "behind_the_tech"})
        return docs

    if suffix == ".json":
        obj = json.loads(content)
        items = obj if isinstance(obj, list) else [obj]
        docs = []
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            text = _clean_text(str(item.get("text") or item.get("transcript") or item.get("body") or ""))
            if not text:
                continue
            title = _clean_text(str(item.get("title") or path.stem))
            doc_id = str(item.get("doc_id") or _stable_id("btt", f"{path.name}:{idx}"))
            docs.append({"doc_id": doc_id, "title": title, "text": text, "source": "behind_the_tech"})
        return docs

    text = _clean_text(content)
    if not text:
        return []
    title = re.sub(r"[_-]+", " ", path.stem).strip()
    return [
        {
            "doc_id": _stable_id("btt", path.name),
            "title": title,
            "text": text,
            "source": "behind_the_tech",
        }
    ]


def load_behind_the_tech_podcasts(
    output_dir: Path = DATA_DIR,
    sample_fraction: float = 1.0,
    seed: int = 42,
    force: bool = False,
) -> Path:
    """
    Download and extract `kevin_scott_podcasts` from Microsoft's official
    `graphrag-benchmarking-datasets` repository into `data/podcasts_corpus.jsonl`.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    corpus_full_path = output_dir / "podcasts_corpus.jsonl"

    if corpus_full_path.exists() and not force:
        print(f"[Podcasts] Reusing existing corpus: {corpus_full_path}")
        records = [
            json.loads(line)
            for line in corpus_full_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        raw_extract_dir = output_dir / "raw_kevin_scott_podcasts"
        raw_extract_dir.mkdir(parents=True, exist_ok=True)

        repo_zip_bytes: bytes | None = None
        last_err: Exception | None = None
        for url in [PODCASTS_REPO_ZIP_URL, *PODCASTS_ALT_ZIP_URLS]:
            try:
                print(f"[Podcasts] Fetching {url} ...")
                resp = requests.get(url, timeout=120)
                resp.raise_for_status()
                repo_zip_bytes = resp.content
                break
            except Exception as exc:
                last_err = exc
        if repo_zip_bytes is None:
            raise RuntimeError(
                f"Failed to download microsoft/graphrag-benchmarking-datasets: {last_err}"
            )

        extracted_files: list[Path] = []
        with zipfile.ZipFile(io.BytesIO(repo_zip_bytes)) as zf:
            names = zf.namelist()
            # Prefer Kevin Scott podcast input text archive (supports current & legacy repo layouts)
            podcast_entries = [
                n
                for n in names
                if (
                    "kevin_scott_podcasts" in n.lower()
                    or ("kevin scott" in n.lower() and "input text" in n.lower())
                )
                and not n.endswith("/")
            ]
            if not podcast_entries:
                podcast_entries = [
                    n for n in names if "kevin scott" in n.lower() and n.lower().endswith((".zip", ".tar", ".tar.gz", ".tgz"))
                ]
            if not podcast_entries:
                raise RuntimeError(
                    "Could not find 'kevin_scott_podcasts' inside the downloaded archive. "
                    f"Top-level sample entries: {names[:15]}"
                )

            for entry in podcast_entries:
                entry_path = Path(entry)
                lower = entry.lower()
                if lower.endswith((".tar.gz", ".tgz", ".tar")):
                    extracted_files.extend(
                        _extract_text_files_from_tar(zf.read(entry), raw_extract_dir)
                    )
                elif lower.endswith(".zip"):
                    extracted_files.extend(
                        _extract_text_files_from_zip(zf.read(entry), raw_extract_dir)
                    )
                elif entry_path.suffix.lower() in {".txt", ".md", ".json", ".jsonl"}:
                    if entry_path.name.lower() in {"readme.md", "license", "license.md"}:
                        continue
                    out_path = raw_extract_dir / entry_path.name
                    out_path.write_bytes(zf.read(entry))
                    extracted_files.append(out_path)

        # Deduplicate extracted paths by filename and parse in deterministic order
        unique_files = sorted({p.name: p for p in extracted_files}.values(), key=lambda p: p.name)
        records = []
        for path in unique_files:
            records.extend(_parse_transcript_file(path))

        if not records:
            raise RuntimeError(
                f"No transcript documents parsed from 'kevin_scott_podcasts' ({len(unique_files)} files checked)."
            )

        records.sort(key=lambda r: r["doc_id"])
        n_written = _write_jsonl(records, corpus_full_path)
        total_words = sum(len(r["text"].split()) for r in records)
        print(
            f"[Podcasts] Saved {n_written} transcripts ({total_words:,} words) -> {corpus_full_path}"
        )

    if sample_fraction < 1.0:
        sampled = _sample_records(records, sample_fraction, seed)
        sample_path = output_dir / f"podcasts_corpus{_sample_suffix(sample_fraction)}.jsonl"
        n_s = _write_jsonl(sampled, sample_path)
        print(
            f"[Podcasts] Deterministic pilot slice (fraction={sample_fraction}, seed={seed}): "
            f"{n_s}/{len(records)} docs -> {sample_path}"
        )
        return sample_path

    return corpus_full_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and normalize Microsoft GraphRAG paper datasets into uniform JSONL."
    )
    parser.add_argument(
        "--dataset",
        choices=["multihop_rag", "podcasts", "all"],
        default="all",
        help="Which dataset(s) to download and normalize.",
    )
    parser.add_argument(
        "--sample-fraction",
        type=float,
        default=1.0,
        help="Deterministic seeded fraction in (0.0, 1.0] (e.g. 0.05 for mandatory 5%% pilot).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Fixed random seed used for deterministic sampling across all models.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DATA_DIR,
        help="Directory to write normalized JSONL files (default: data/).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and overwrite existing normalized files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not (0.0 < args.sample_fraction <= 1.0):
        raise SystemExit(f"ERROR: --sample-fraction must be in (0.0, 1.0], got {args.sample_fraction}")

    if args.dataset in {"multihop_rag", "all"}:
        load_multihop_rag(
            output_dir=args.output_dir,
            sample_fraction=args.sample_fraction,
            seed=args.seed,
            force=args.force,
        )
    if args.dataset in {"podcasts", "all"}:
        load_behind_the_tech_podcasts(
            output_dir=args.output_dir,
            sample_fraction=args.sample_fraction,
            seed=args.seed,
            force=args.force,
        )


if __name__ == "__main__":
    main()
