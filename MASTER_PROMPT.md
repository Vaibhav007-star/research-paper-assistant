# MASTER PROMPT — Research Paper Assistant

## 0. Identity
| Field | Value |
|---|---|
| Roadmap # | 39 |
| Level | Advanced |
| Priority | 5/5 (⭐⭐⭐⭐⭐) |
| Repo name | `research-paper-assistant` |
| One-line pitch | Hybrid semantic + lexical RAG assistant over real Kaggle arXiv papers (`spsayakpaul/arxiv-paper-abstracts`) with citation-grounded synthesis and a 3D latent topic manifold. |

## 1. Problem statement
Researchers and ML engineers waste hours scanning hundreds of arXiv abstracts to locate relevant prior work, compare methods across subfields, and synthesize grounded answers with exact paper citations. Keyword search misses semantic synonyms; naive chatbots hallucinate citations. This assistant grounds every answer in retrieved real papers and exposes *why* each paper was retrieved.

## 2. Dataset (REAL DATA ONLY)
| Field | Value |
|---|---|
| Source | Kaggle `spsayakpaul/arxiv-paper-abstracts` |
| URL | https://www.kaggle.com/datasets/spsayakpaul/arxiv-paper-abstracts |
| Licence | CC0 / Public arXiv metadata |
| Fetch command | `python scripts/fetch_data.py` |

## 3. Architecture
```
data/raw/arxiv/*.csv -> src/index_builder.py (clean, TF-IDF + TruncatedSVD 128D + 3D UMAP/SVD coords)
                              |
                     src/rag.py (hybrid lexical + semantic cosine retrieval + extractive citation synthesizer)
                              |
                     app.py (FastAPI) -> templates/index.html + static/ (CSS, JS, Three.js 3D Manifold)
```

## 4. UI/UX & 3D Specification
- **Design direction**: Academic Knowledge Observatory — deep space slate (`#060810`), violet (`#8b5cf6`) & cyan (`#22d3ee`) citation trails, `Space Grotesk` + `Inter` + `JetBrains Mono`.
- **3D view**: Interactive Three.js 3D Semantic Paper Manifold (`SVD1 × SVD2 × SVD3`) colored by primary arXiv category (`cs.CV`, `cs.LG`, `cs.CL`, `stat.ML`, `cs.AI`, etc.), with glowing retrieval beams connecting the query focus to the top-k cited papers.
