---
name: mealtime-watch-advisor
description: Suggest high-value, hands-free YouTube videos, talks, and learning content to watch while eating. Use whenever the user mentions they are eating, having breakfast, lunch, dinner, or a snack, taking a food break, or asks what to watch during a meal.
---

# Mealtime Watch Advisor

Recommends curated, hands-free video content tailored to meal duration, mental energy, and current internship progress so mealtime stays relaxing yet productive.

## When to Use

- The user mentions they are eating, grabbing breakfast, lunch, dinner, or snacks, or taking a meal break.
- The user asks for something productive, motivating, or educational to watch while eating.

## Steps

1. **Check Current Context Lightly:**
   - Optionally glance at `PROGRESS.md` to see which phase or topic the user is currently working on (e.g., Python/Graphs, Embeddings/FAISS, GraphRAG extraction/Leiden, async Map-Reduce, or evaluation).
   - Infer meal duration from context (snack: ~10–15 min, full meal: ~20–35 min) and check whether the user sounds tired or energized. Default to a 20-minute recommendation if unspecified rather than asking questions while their food gets cold.

2. **Pick One Primary Recommendation + One Lighter Backup:**
   - Rotate across three categories suited for hands-free viewing (no coding or note-taking required):
     - **Effective Use of LLMs & Agentic Workflows:** Prompt engineering, context engineering, AI coding workflows, or practical LLM tooling demos (e.g., AI Jason, Cole Medin, Sabrina Ramonov, IBM Technology).
     - **AI/ML & GraphRAG Visual Intuition:** Conceptual breakdowns of embeddings, knowledge graphs, community detection, or paper walkthroughs aligned with their current `PROGRESS.md` phase (e.g., 3Blue1Brown, Andrej Karpathy, AI Explained, Two Minute Papers).
     - **Calm Motivation & Engineering Mindset:** Builder interviews, placement/research mindset, or focused founder talks without loud clickbait hype (e.g., Dwarkesh Patel, Lex Fridman clips, Stanford eCorner).

3. **Format for Zero-Friction Viewing:**
   - **Primary Pick:** Channel/topic, approximate runtime, and one sentence on why it fits their current phase or energy.
   - **Lighter Backup:** A lower-cognitive-load option (high-level AI news or builder story) in case they are mentally drained.
   - Suggest a comfortable playback speed (`1.25x` or `1.5x`) and keep the reply short and scannable so they can hit play immediately.

## Constraints

- Avoid assigning coding drills, LeetCode problems, or dense paper-reading tasks during a meal; keep recommendations strictly passive and hands-free.
- Skip clickbait hype channels in favor of clear visual explainers, real demos, and thoughtful conversations.