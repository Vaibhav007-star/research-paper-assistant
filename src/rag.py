"""Hybrid lexical + semantic RAG engine with citation-grounded synthesis."""

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize


class ResearchRAG:
    """Loads precomputed TF-IDF + SVD index and answers queries with grounded citations."""

    def __init__(self, proc_dir: Path) -> None:
        self.proc_dir = proc_dir
        self.tfidf = sparse.load_npz(proc_dir / "tfidf_matrix.npz")
        self.dense = np.load(proc_dir / "dense_svd.npy")
        self.coords_3d = np.load(proc_dir / "coords_3d.npy")
        with (proc_dir / "models.pkl").open("rb") as f:
            bundle = pickle.load(f)
        self.vectorizer = bundle["vectorizer"]
        self.svd = bundle["svd"]
        self.coord_scale = bundle["coord_scale"]
        self.papers: list[dict[str, Any]] = json.loads(
            (proc_dir / "papers_meta.json").read_text(encoding="utf-8")
        )

    def query(
        self,
        question: str,
        top_k: int = 6,
        alpha: float = 0.55,
        term_filter: str = "all",
    ) -> dict[str, Any]:
        """Run hybrid retrieval and synthesize a citation-grounded summary."""
        q = question.strip()
        if not q:
            raise ValueError("Query must not be empty.")

        q_tfidf = self.vectorizer.transform([q])
        q_dense = normalize(self.svd.transform(q_tfidf), norm="l2").astype(np.float32)

        lex_scores = cosine_similarity(q_tfidf, self.tfidf).ravel()
        sem_scores = (self.dense @ q_dense.T).ravel()
        hybrid = (1.0 - alpha) * lex_scores + alpha * sem_scores

        if term_filter and term_filter != "all":
            mask = np.array(
                [term_filter in p["terms"] for p in self.papers], dtype=bool
            )
            hybrid = np.where(mask, hybrid, -1.0)

        k = max(1, min(top_k, len(self.papers)))
        top_indices = np.argpartition(hybrid, -k)[-k:]
        top_indices = top_indices[np.argsort(hybrid[top_indices])[::-1]]

        results = []
        for rank, idx in enumerate(top_indices, start=1):
            idx_int = int(idx)
            if hybrid[idx_int] < 0:
                continue
            p = self.papers[idx_int]
            results.append(
                {
                    "rank": rank,
                    "id": p["id"],
                    "title": p["title"],
                    "summary": p["summary"],
                    "primary_term": p["primary_term"],
                    "terms": p["terms"],
                    "xyz": p["xyz"],
                    "hybrid_score": round(float(hybrid[idx_int]), 4),
                    "lexical_score": round(float(lex_scores[idx_int]), 4),
                    "semantic_score": round(float(sem_scores[idx_int]), 4),
                }
            )

        q_xyz_raw = q_dense[0, :3]
        q_xyz = np.clip(q_xyz_raw / self.coord_scale, -1.2, 1.2) * 2.8
        synthesis = self._synthesize(q, results)

        return {
            "query": q,
            "alpha": alpha,
            "term_filter": term_filter,
            "query_xyz": [round(float(v), 4) for v in q_xyz],
            "synthesis": synthesis,
            "citations": results,
        }

    def _synthesize(self, question: str, citations: list[dict[str, Any]]) -> str:
        """Build an extractive, zero-hallucination synthesis grounded in top-k abstracts."""
        if not citations:
            return "No matching papers found under the selected category filter."

        q_tokens = set(re.findall(r"[a-z0-9]{3,}", question.lower()))
        snippets: list[str] = []
        for c in citations[:4]:
            sents = re.split(r"(?<=[.!?])\s+", c["summary"])
            best_sent = sents[0] if sents else c["summary"]
            best_overlap = -1
            for s in sents:
                s_tokens = set(re.findall(r"[a-z0-9]{3,}", s.lower()))
                overlap = len(q_tokens & s_tokens)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_sent = s
            snippets.append(f"[{c['rank']}] {best_sent.strip()}")

        lead = (
            f"Based on the top {len(citations)} retrieved arXiv papers "
            f"(strongest match: {citations[0]['primary_term']}, score {citations[0]['hybrid_score']:.2f}):"
        )
        return lead + "\n\n" + "\n".join(snippets)
