---
name: jupyter-dgx
description: Safely interact with, sync, and execute code on the remote NVIDIA DGX Jupyter environment while strictly confining all writes and package installations to the Mehul/ directory and its virtual environment.
---

# Remote DGX Jupyter Execution Workflow

Use this workflow whenever the user asks to run, test, debug, install packages, or manage notebooks/scripts on the remote NVIDIA DGX Jupyter server.

## 1. Non-Negotiable Sandbox Guardrails
Before generating or running ANY command or notebook cell:
- **Allowed Write Path:** ONLY inside `<PARENT_DIR>/Mehul/` (all repos, `.py` files, `.ipynb` notebooks, `output/`, caches, logs, and virtual environments).
- **Allowed Read-Only Scope:** You may inspect parent/sibling directories (e.g., `ls ..`, checking shared datasets/models, running `nvidia-smi`, `free -h`, `which vllm`) using strictly read-only commands.
- **Forbidden Actions:**
  - NEVER run `pip install` or `conda install` outside `Mehul/.venv` (no `--user`, no base/root Python installs).
  - NEVER write, move, chmod, or delete any file outside `Mehul/`.
  - NEVER auto-execute (`// turbo`) destructive commands (`rm`, `mv`, `git reset --hard`) on the remote host—always require explicit user approval.

## 2. Step-by-Step Execution Procedure

### Step 1: Verify Sandbox & Virtual Environment
Always ensure the active working directory is inside `Mehul/` and the isolated virtual environment is active before running Python or installing packages:
```bash
pwd  # Must end with /Mehul or /Mehul/<repo>
# Create once if missing:
# python3 -m venv ~/.../Mehul/.venv  (or inside Mehul/)
source ./Mehul/.venv/bin/activate
which python  # Must point inside Mehul/.venv/bin/python
