---
description: Directly write boilerplate or library-only code for low-ROI components
---
1. Confirm the requested task is Mode 2 (DELEGATE) in `AGENTS.md` (e.g., Leiden wrapper, prompt templates, file loaders).
2. If the user accidentally asked to delegate a Mode 1 (HAND-CODE) task, gently push back and remind them why it matters for Adobe/Amex OAs, asking if they want to switch to `/coach`.
3. Otherwise, write clean, modular, type-hinted Python code directly into the workspace.
4. End with a 3-bullet conceptual brief explaining the inputs/outputs so the user understands the black box.