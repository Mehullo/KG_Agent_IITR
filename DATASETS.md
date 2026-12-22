# GraphRAG Evaluation & Knowledge Graph Datasets

> **Key Reality Check (Edge et al., 2025 — Section 2.4 & 3.1.2–3.1.3):**  
> There is **no widely accepted human-curated dataset** that contains Microsoft GraphRAG-style prose descriptions for every entity and relationship, because those descriptions are *abstractive LLM summaries* rather than fixed labels.  
> To rigorously validate your pipeline (`01_chunker.py` → `03_extractor.py` → `04_graph_builder.py` → `05_summarizer.py` → `06_map_reduce.py`), combine:
> 1. **GraphRAG-literature corpora** compared against an official `microsoft/graphrag` reference run on the exact same documents, and
> 2. **Gold Text-to-KG benchmarks** to quantitatively test entity extraction, relation extraction, and coreference/deduplication.

---

## Tier 1: GraphRAG & Global Sensemaking Benchmarks *(Primary — Matches the Paper)*

| Dataset | Popularity | Link / Download | Relevance to Edge et al. (2025) | Notes & Paper Baseline Numbers |
| :--- | :--- | :--- | :--- | :--- |
| **MultiHop-RAG (News Articles)** *(Tang & Yang, 2024)* | ⭐⭐⭐⭐⭐ | **Hugging Face (actual data):** https://huggingface.co/datasets/yixuantt/MultiHopRAG (`corpus.json`, ~6.79 MB under **Files and versions**)<br>**GitHub (code only):** https://github.com/yixuantt/MultiHop-RAG | **Literally used in the paper** (Section 4.1.1, Table 2, **Figure 4** Leiden communities) | `3,197` chunks (`600` tok, `100` overlap, ~1.7M tokens) → **`15,754` nodes, `19,520` edges**<br>Communities: **`C0=55`, `C1=555`, `C2=1,797`, `C3=2,142`**<br>Also includes multi-hop QA queries. |
| ***Behind the Tech* Podcast Transcripts** *(Scott, 2024)* | ⭐⭐⭐⭐ | https://www.microsoft.com/en-us/behind-the-tech | **Literally the other dataset in the paper** (Section 4.1.1, Table 2) | `1,669` chunks (~1M tokens) → **`8,564` nodes, `20,691` edges**<br>Communities: **`C0=34`, `C1=367`, `C2=969`, `C3=1,310`**<br>Great for conversational entity drift. |
| **HotpotQA** *(Yang et al., 2018)* | ⭐⭐⭐⭐⭐ | https://hotpotqa.github.io/ (also on Hugging Face: `hotpotqa/hotpot_qa`) | **Used in Appendix A.2 (Figure 3)** | Used by Microsoft to benchmark **chunk size (`600` vs `1200` vs `2400`)** and **self-reflection gleaning (`0–3` iterations)** — ideal for testing `01_chunker.py` + `03_extractor.py`. |
| **GraphRAG-Bench** *(2025)* | ⭐⭐⭐⭐ | Search `GraphRAG-Bench` on arXiv / GitHub | Built specifically to benchmark **rich-description GraphRAG** vs. Vector RAG | College textbooks across multiple domains; evaluates fact retrieval, multi-hop reasoning, and contextual summarization. |
| **UltraDomain** *(from LightRAG)* | ⭐⭐⭐⭐ | Search `LightRAG` / `UltraDomain` on GitHub | Standard cross-domain corpus for GraphRAG vs. LightRAG vs. Vector RAG | Long documents across Agriculture, CS, Law, and Mix — tests entity-type prompt generalization. |
| ***A Christmas Carol*** *(Project Gutenberg)* | ⭐⭐⭐⭐⭐ *(tutorials)* | https://www.gutenberg.org/ebooks/46 | **De facto `microsoft/graphrag` quickstart corpus** | ~30k words; fast end-to-end sanity check with lots of published GraphRAG visualizations online to compare against. |

### Quick Download: MultiHop-RAG `corpus.json`
The actual dataset files live on **Hugging Face** (not inside the GitHub repo):
- Direct browser download: go to https://huggingface.co/datasets/yixuantt/MultiHopRAG → **Files and versions** → download `corpus.json` (~6.79 MB).
- Python (`datasets` library):
  ```python
  from datasets import load_dataset
  dataset = load_dataset("yixuantt/MultiHopRAG")
  ```
- CLI (`huggingface-cli`):
  ```bash
  huggingface-cli download yixuantt/MultiHopRAG corpus.json --repo-type dataset
  ```

---

## Tier 2: Classic Text → Gold KG Benchmarks *(For Quantitative Unit Testing)*
These do **not** have GraphRAG-style prose descriptions, but they give you **human-annotated gold entities, directed relations, and coreference clusters** to measure precision/recall and deduplication accuracy.

| Dataset | Popularity | Link / Download | What It Tests in Your Pipeline |
| :--- | :--- | :--- | :--- |
| **Re-DocRED** *(prefer over original DocRED)* | ⭐⭐⭐⭐⭐ | https://github.com/tonytan48/Re-DocRED | Multi-paragraph Wikipedia docs (`sents` = source text) with gold entities, **coreference clusters** (deduplication), and **inter-sentence relations**. Fixes missing triples from original DocRED. |
| **SciERC** *(Luan et al., EMNLP 2018)* | ⭐⭐⭐⭐ | **Official (~2 MB raw JSON is all you need — skip the 655 MB processed ELMo download):** https://nlp.cs.washington.edu/sciIE/<br>**HF Mirror:** https://huggingface.co/datasets/hrithikpiyush/scierc | 500 AI/CS paper abstracts. `sentences` = source document text; `ner` = nodes (`Task`, `Method`, `Metric`, `Material`, etc.); `relations` = directed edges; `clusters` = gold coreference merges. |
| **WebNLG 3.0** | ⭐⭐⭐⭐ | Hugging Face: `web_nlg` | Small, clean DBpedia-aligned `(subject, predicate, object)` triples paired with short natural-language text — fast unit test for `03_extractor.py` prompt/schema changes. |
| **T-REx (sampled)** | ⭐⭐⭐ | https://hadyelsahar.github.io/t-rex/ | Wikipedia paragraphs aligned directly to **Wikidata**. Sample 50–100 articles rather than downloading the full dump. |

---

## Tier 3: Reference Graph Artifacts *(With Node & Edge Descriptions)*

1. **Generate your own exact reference graph (Recommended):**  
   Run official `microsoft/graphrag` (`pip install graphrag`) with `snapshots.graphml: true` in `settings.yaml` on the **exact same documents, model, chunk size (`600`), and overlap (`100`)**. Compare your outputs directly against:
   - `entities.parquet` (node name, type, **description**, degree)
   - `relationships.parquet` (source, target, **description**, weight)
   - `communities.parquet` & `community_reports.parquet`
   - `graph.graphml` (for NetworkX / Gephi visual inspection)
2. **Pre-built schema inspection example:**  
   `parlorsky/legal-rag-benchmark-ru` on Hugging Face ships pre-computed `entities.parquet`, `relationships.parquet`, `communities.parquet`, and `community_reports.parquet` (Russian legal domain — useful for inspecting the exact output format).

---

## How to Compare Your Graph vs. a Reference Graph

1. **Topology & Scale (vs. Paper Table 2 / Section 5.1):**
   - Node count, edge count, node-to-edge ratio
   - Connected components & giant-component fraction
   - Degree distribution (are the key domain concepts/people in the top-10 degree?)
   - Leiden community counts across levels `C0`–`C3`
2. **Soft Entity & Edge Matching:**
   - Do **not** rely only on exact string match (e.g., `"GRAPH RAG"` vs. `"GraphRAG"`).
   - Match predicted entities/edges to reference ones using embedding cosine similarity (`>= 0.85` via `local_embedder.py`) or an LLM-as-a-judge check.
3. **Description Quality (GraphRAG-Specific):**
   - LLM-as-a-judge comparing your node/edge descriptions vs. official `microsoft/graphrag` descriptions for **faithfulness** and **completeness** (or Claimify factual claim count).
4. **Downstream Evaluation (Paper Section 3.3 & Figure 2):**
   - Head-to-head win rate vs. Vector RAG (`02_vector_rag.py`) on **Comprehensiveness**, **Diversity**, **Empowerment**, and **Directness** (with position-bias swapping in `07_evaluator.py`).
