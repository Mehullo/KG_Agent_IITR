---
description: End-of-day check-in, auto-commenting, PROGRESS.md update, and git push
---
1. Read `PROGRESS.md` and run `git status` + `git diff --stat` to inspect everything written today.
2. Ask the user 3 short questions:
   - What did you finish today, and where did you get stuck?
   - How is your energy/confidence level (1-5)?
   - How many hours do you realistically have tomorrow?
3. Wait for their reply. Then:
   - Give grounded feedback and re-scope tomorrow's plan if anything slipped.
   - Add concise docstrings and inline comments to today's modified `.py` files without changing their behavior.
   - Update `PROGRESS.md` with today's log, checked milestones, and tomorrow's exact starting step.
   - Run `git add -A`, commit with a descriptive message (`Day X: <summary>`), and run `git push origin main`.