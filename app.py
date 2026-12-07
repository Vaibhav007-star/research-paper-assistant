"""FastAPI backend for Research Paper Assistant."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.rag import ResearchRAG

PROJECT_ROOT = Path(__file__).resolve().parent
PROC_DIR = PROJECT_ROOT / "data" / "processed"
TEMPLATES_DIR = PROJECT_ROOT / "templates"
STATIC_DIR = PROJECT_ROOT / "static"

app = FastAPI(title="Research Paper Assistant", version="1.0.0")
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_RAG_ENGINE: ResearchRAG | None = None


def get_rag() -> ResearchRAG:
    global _RAG_ENGINE
    if _RAG_ENGINE is None:
        if not (PROC_DIR / "tfidf_matrix.npz").exists():
            raise HTTPException(status_code=503, detail="RAG index not built yet.")
        _RAG_ENGINE = ResearchRAG(PROC_DIR)
    return _RAG_ENGINE


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=500)
    top_k: int = Field(6, ge=1, le=20)
    alpha: float = Field(0.55, ge=0.0, le=1.0)
    term_filter: str = Field("all")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_path = TEMPLATES_DIR / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="Template missing")
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/metrics")
def get_metrics() -> Any:
    path = PROC_DIR / "metrics.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="metrics.json missing")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/manifold")
def get_manifold() -> Any:
    path = PROC_DIR / "manifold_sample.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="manifold_sample.json missing")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/paper/{paper_id}")
def get_paper(paper_id: int) -> Any:
    rag = get_rag()
    if paper_id < 0 or paper_id >= len(rag.papers):
        raise HTTPException(status_code=404, detail="Paper not found")
    return rag.papers[paper_id]


@app.post("/api/query")
def query_papers(req: QueryRequest) -> dict[str, Any]:
    rag = get_rag()
    return rag.query(
        question=req.query,
        top_k=req.top_k,
        alpha=req.alpha,
        term_filter=req.term_filter,
    )


@app.get("/api/search")
def quick_search(q: str = Query(..., min_length=2), top_k: int = Query(6, ge=1, le=20)) -> dict[str, Any]:
    rag = get_rag()
    return rag.query(question=q, top_k=top_k)
