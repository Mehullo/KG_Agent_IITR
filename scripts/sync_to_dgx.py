"""
Rapid Laptop-to-DGX File Sync via Jupyter Server Contents REST API (Mode 2)

Uploads modified `.py` files from `graphrag/` directly into `Mehul/<repo_name>/...`
on the remote NVIDIA DGX Jupyter server.

Safety Guardrails:
  - Reads `DGX_JUPYTER_URL`, `DGX_JUPYTER_TOKEN`, and `DGX_REPO_NAME` from `.env`
    (never hardcodes credentials in tracked files).
  - Enforces a hard path assertion refusing any remote target that does not start
    with `Mehul/`.

Usage:
  python scripts/sync_to_dgx.py --file graphrag/03_extractor.py
  python scripts/sync_to_dgx.py --all
  python scripts/sync_to_dgx.py --all --dry-run
"""

from __future__ import annotations

import argparse
import base64
import os
import posixpath
import re
from pathlib import Path
from typing import Iterable
from urllib.parse import urlsplit, urlunsplit

import requests
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env")

DEFAULT_REPO_NAME = os.getenv("DGX_REPO_NAME", "KG_Agent_IITR")


def _normalize_base_url(raw_url: str) -> str:
    """Normalize DGX_JUPYTER_URL by stripping accidental /lab?... or /tree?... suffixes."""
    cleaned = raw_url.strip()
    if not cleaned:
        return ""
    parsed = urlsplit(cleaned)
    if parsed.scheme and parsed.netloc:
        path = re.sub(r"/(?:lab|tree)(?:/.*)?$", "", parsed.path or "").rstrip("/")
        return urlunsplit((parsed.scheme, parsed.netloc, path, "", "")).rstrip("/")
    return re.sub(r"/(?:lab|tree)(?:/.*)?$", "", cleaned.split("?", 1)[0].split("#", 1)[0]).rstrip("/")


def _build_remote_path(repo_name: str, local_rel_path: str) -> str:
    """Construct and strictly validate remote Jupyter path under `Mehul/`."""
    clean_repo = repo_name.strip().strip("/")
    clean_rel = local_rel_path.replace("\\", "/").lstrip("/")
    normalized = posixpath.normpath(posixpath.join("Mehul", clean_repo, clean_rel))
    if not normalized.startswith("Mehul/") or ".." in normalized.split("/"):
        raise ValueError(
            f"SANDBOX VIOLATION: Refusing to upload to remote path outside 'Mehul/': {normalized}"
        )
    return normalized


def _ensure_remote_dir(
    session: requests.Session,
    base_url: str,
    remote_dir: str,
    dry_run: bool = False,
) -> None:
    """Ensure each directory component under `Mehul/` exists on the Jupyter server."""
    normalized = posixpath.normpath(remote_dir.strip("/"))
    if not normalized.startswith("Mehul"):
        raise ValueError(f"SANDBOX VIOLATION: Remote dir must start with 'Mehul': {normalized}")

    parts = normalized.split("/")
    current = ""
    for part in parts:
        current = part if not current else f"{current}/{part}"
        if current == "Mehul":
            continue
        assert current.startswith("Mehul/"), f"Unsafe dir path: {current}"
        url = f"{base_url}/api/contents/{current}"
        if dry_run:
            continue
        resp = session.get(url, params={"content": 0}, timeout=20)
        if resp.status_code == 404:
            mk = session.put(url, json={"type": "directory"}, timeout=20)
            mk.raise_for_status()
        elif resp.status_code >= 400:
            resp.raise_for_status()


def upload_file_to_dgx(
    session: requests.Session,
    base_url: str,
    repo_name: str,
    local_path: Path,
    dry_run: bool = False,
) -> str:
    """Upload a single local file via `PUT /api/contents/Mehul/<repo_name>/...`."""
    resolved = local_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Local file not found: {resolved}")

    try:
        rel_path = resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError as exc:
        raise ValueError(f"File must be inside repo root ({REPO_ROOT}): {resolved}") from exc

    remote_path = _build_remote_path(repo_name, rel_path)
    # Hard safety assertion required by DGX sandbox policy.
    assert remote_path.startswith("Mehul/"), f"Blocked non-Mehul remote path: {remote_path}"

    remote_dir = posixpath.dirname(remote_path)
    _ensure_remote_dir(session, base_url, remote_dir, dry_run=dry_run)

    url = f"{base_url}/api/contents/{remote_path}"
    if dry_run:
        print(f"[DRY RUN] Would PUT {rel_path} -> {url}")
        return remote_path

    raw_bytes = resolved.read_bytes()
    try:
        text_content = raw_bytes.decode("utf-8")
        payload = {
            "type": "file",
            "format": "text",
            "content": text_content,
        }
    except UnicodeDecodeError:
        payload = {
            "type": "file",
            "format": "base64",
            "content": base64.b64encode(raw_bytes).decode("ascii"),
        }

    resp = session.put(url, json=payload, timeout=60)
    resp.raise_for_status()
    print(f"[SYNCED] {rel_path} -> {remote_path} ({len(raw_bytes):,} bytes)")
    return remote_path


def collect_target_files(file_arg: str | None, sync_all: bool) -> list[Path]:
    if file_arg and sync_all:
        raise ValueError("Specify either --file <path> or --all, not both.")
    if not file_arg and not sync_all:
        raise ValueError("Specify --file <path> or --all.")
    if file_arg:
        p = Path(file_arg)
        return [p if p.is_absolute() else (REPO_ROOT / p)]
    graphrag_dir = REPO_ROOT / "graphrag"
    return sorted(p for p in graphrag_dir.glob("*.py") if p.is_file())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Upload local graphrag/*.py files to Mehul/<repo_name>/ on the remote DGX."
    )
    parser.add_argument("--file", help="Single local file path to upload (e.g. graphrag/03_extractor.py).")
    parser.add_argument("--all", action="store_true", help="Upload all graphrag/*.py files.")
    parser.add_argument(
        "--repo-name",
        default=DEFAULT_REPO_NAME,
        help=f"Remote repository folder under Mehul/ (default: {DEFAULT_REPO_NAME}).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate paths without uploading.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_url = _normalize_base_url(os.getenv("DGX_JUPYTER_URL", ""))
    token = os.getenv("DGX_JUPYTER_TOKEN", "").strip()

    if not base_url:
        raise SystemExit("ERROR: DGX_JUPYTER_URL is not set in .env")
    if not args.dry_run and (not token or token == "REPLACE_WITH_YOUR_TOKEN"):
        raise SystemExit("ERROR: Set a valid DGX_JUPYTER_TOKEN in your local .env before syncing.")

    targets: Iterable[Path] = collect_target_files(args.file, args.all)
    session = requests.Session()
    if token and token != "REPLACE_WITH_YOUR_TOKEN":
        session.headers["Authorization"] = f"token {token}"

    uploaded = 0
    for target in targets:
        upload_file_to_dgx(session, base_url, args.repo_name, target, dry_run=args.dry_run)
        uploaded += 1

    print(f"\nDone: {uploaded} file(s) {'validated' if args.dry_run else 'synced'} under Mehul/{args.repo_name}/.")


if __name__ == "__main__":
    main()
