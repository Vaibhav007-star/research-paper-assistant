# Research Paper Assistant

> Roadmap #39 (Advanced, Priority 5/5) — Hybrid lexical + 48D SVD semantic RAG assistant over **real arXiv research papers** from Kaggle (`spsayakpaul/arxiv-paper-abstracts`), featuring citation-grounded extractive synthesis and an interactive **Three.js 3D Semantic Paper Manifold**.

## Features
- **Real Kaggle Dataset**: `spsayakpaul/arxiv-paper-abstracts` (51,774 raw rows, deduplicated into clean scholarly abstracts with arXiv subject categories).
- **Hybrid RAG Retrieval (`src/rag.py`)**: Blends TF-IDF cosine similarity (lexical precision) with 48D TruncatedSVD semantic similarity (latent topic recall), configurable via `alpha` and category filters.
- **Zero-Hallucination Grounded Synthesis**: Extracts query-aligned evidence sentences directly from top-k retrieved abstracts with `[1]`, `[2]` inline citations.
- **3D Semantic Paper Manifold (`static/js/manifold3d.js`)**: Plots papers in `SVD1 × SVD2 × SVD3` space colored by arXiv category, drops a live **Query Beacon**, and draws **Citation Beams** to the top-k retrieved papers.

## Quickstart
```bash
pip install -r requirements.txt
python scripts/fetch_data.py
python -m src.index_builder
uvicorn app:app --host 127.0.0.1 --port 8002
```

## Run Tests
```bash
python -m pytest -v
```
