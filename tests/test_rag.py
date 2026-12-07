"""Tests for Research Paper Assistant RAG engine and FastAPI API."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app import app


def test_health() -> None:
    client = TestClient(app)
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_rag_query_and_metrics_when_indexed() -> None:
    proc_dir = Path(__file__).resolve().parents[1] / "data" / "processed"
    if not (proc_dir / "tfidf_matrix.npz").exists():
        return

    client = TestClient(app)
    m = client.get("/api/metrics")
    assert m.status_code == 200
    assert m.json()["unique_papers"] > 10000

    q = client.post(
        "/api/query",
        json={"query": "vision transformer image segmentation", "top_k": 4, "alpha": 0.55},
    )
    assert q.status_code == 200
    data = q.json()
    assert len(data["citations"]) == 4
    assert len(data["query_xyz"]) == 3
    assert "[1]" in data["synthesis"]

    paper = client.get(f"/api/paper/{data['citations'][0]['id']}")
    assert paper.status_code == 200
    assert "title" in paper.json()
