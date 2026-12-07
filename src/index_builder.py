"""Build hybrid TF-IDF + SVD RAG index and 3D manifold from real arXiv abstracts."""

from __future__ import annotations

import ast
import json
import pickle
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def _parse_terms(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    if not isinstance(val, str) or not val.strip():
        return ["other"]
    try:
        parsed = ast.literal_eval(val)
        if isinstance(parsed, list) and parsed:
            return [str(x).strip() for x in parsed if str(x).strip()]
    except (ValueError, SyntaxError):
        pass
    return [val.strip()]


def build_index(project_root: Path) -> dict[str, Any]:
    """Clean arxiv_data.csv, fit TF-IDF + TruncatedSVD, and export processed artifacts."""
    raw_csv = project_root / "data" / "raw" / "arxiv" / "arxiv_data.csv"
    proc_dir = project_root / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_csv)
    raw_rows = len(df)
    df = df.dropna(subset=["titles", "summaries"]).copy()
    df["titles"] = df["titles"].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    df["summaries"] = df["summaries"].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    df = df.drop_duplicates(subset=["titles"]).reset_index(drop=True)

    terms_list = [_parse_terms(t) for t in df["terms"]]
    primary_terms = [t[0] if t else "other" for t in terms_list]
    df["primary_term"] = primary_terms
    df["terms_parsed"] = terms_list
    df["abstract_words"] = df["summaries"].str.split().str.len()

    corpus_texts = (df["titles"] + ". " + df["summaries"]).tolist()

    vectorizer = TfidfVectorizer(
        max_features=20000,
        ngram_range=(1, 2),
        stop_words="english",
        sublinear_tf=True,
        min_df=3,
    )
    tfidf_matrix = vectorizer.fit_transform(corpus_texts)

    svd = TruncatedSVD(n_components=48, random_state=42)
    dense_48 = svd.fit_transform(tfidf_matrix)
    dense_48 = normalize(dense_48, norm="l2").astype(np.float32)

    # First 3 SVD components scaled to [-3.2, 3.2] for 3D WebGL manifold
    coords_raw = dense_48[:, :3].copy()
    scale = np.percentile(np.abs(coords_raw), 98, axis=0)
    scale[scale == 0] = 1.0
    coords_3d = np.clip(coords_raw / scale, -1.2, 1.2) * 2.8

    # Save sparse TF-IDF + dense SVD + models
    sparse.save_npz(proc_dir / "tfidf_matrix.npz", tfidf_matrix)
    np.save(proc_dir / "dense_svd.npy", dense_48)
    np.save(proc_dir / "coords_3d.npy", coords_3d.astype(np.float32))
    with (proc_dir / "models.pkl").open("wb") as f:
        pickle.dump({"vectorizer": vectorizer, "svd": svd, "coord_scale": scale}, f)

    papers_meta = [
        {
            "id": int(idx),
            "title": row.titles,
            "summary": row.summaries,
            "primary_term": row.primary_term,
            "terms": row.terms_parsed,
            "words": int(row.abstract_words),
            "xyz": [round(float(coords_3d[idx, 0]), 4), round(float(coords_3d[idx, 1]), 4), round(float(coords_3d[idx, 2]), 4)],
        }
        for idx, row in enumerate(df.itertuples(index=False))
    ]
    (proc_dir / "papers_meta.json").write_text(
        json.dumps(papers_meta, ensure_ascii=False), encoding="utf-8"
    )

    # Stratified sample of 2,000 points for smooth 60fps 3D WebGL manifold
    step = max(1, len(papers_meta) // 2000)
    manifold_sample = [
        {
            "id": p["id"],
            "title": p["title"],
            "primary_term": p["primary_term"],
            "xyz": p["xyz"],
        }
        for p in papers_meta[::step][:2000]
    ]
    (proc_dir / "manifold_sample.json").write_text(
        json.dumps(manifold_sample, ensure_ascii=False), encoding="utf-8"
    )

    term_counts = Counter(primary_terms)
    all_term_counts = Counter(t for ts in terms_list for t in ts)
    metrics = {
        "raw_rows": int(raw_rows),
        "unique_papers": len(papers_meta),
        "duplicates_removed": int(raw_rows - len(papers_meta)),
        "vocab_size": len(vectorizer.vocabulary_),
        "svd_dims": 48,
        "explained_variance_ratio_sum": round(float(svd.explained_variance_ratio_.sum()), 4),
        "median_abstract_words": int(df["abstract_words"].median()),
        "top_primary_terms": [{"term": k, "count": v} for k, v in term_counts.most_common(10)],
        "top_all_terms": [{"term": k, "count": v} for k, v in all_term_counts.most_common(12)],
    }
    (proc_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return metrics


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    res = build_index(root)
    print(json.dumps(res, indent=2))
