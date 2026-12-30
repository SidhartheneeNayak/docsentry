"""HTTP API + human review UI.

POST /claims            upload documents -> 202 + claim_id (processing is async, via the queue)
GET  /claims/{id}       status, decision, cited clauses, per-step trace
GET  /claims            list (filter by status / route)
POST /claims/{id}/review  reviewer decision (audit trail)
POST /policies/{slug}   upload + index a policy wording
GET  /stats             automation rate, cost, latency, reviewer overturn rate
GET  /                  review queue UI
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import uuid
from collections.abc import Iterator
from contextlib import asynccontextmanager
from datetime import date
from importlib import resources
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ValidationError

from docsentry.config import get_settings
from docsentry.extraction.schemas import PolicyContext
from docsentry.store import queue
from docsentry.store.db import connect, init_db

log = logging.getLogger("docsentry.api")
settings = get_settings()
UPLOAD_DIR = Path(os.environ.get("UPLOAD_DIR", "storage/uploads"))
ALLOWED = {".pdf", ".png", ".jpg", ".jpeg", ".webp"}
MAX_FILE_MB = 15


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not settings.database_url:
        raise RuntimeError("DATABASE_URL is required for the API")
    init_db(settings.database_url)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    if os.environ.get("RUN_WORKER_IN_API", "").lower() in {"1", "true"}:
        from docsentry.worker import start_background_worker

        app.state.worker = start_background_worker(settings)
    yield
    if getattr(app.state, "worker", None):
        app.state.worker.stop_event.set()


app = FastAPI(title="DocSentry", version="0.1.0", lifespan=lifespan)


def db() -> Iterator:
    conn = connect(settings.database_url)
    try:
        yield conn
    finally:
        conn.close()


def _save(upload: UploadFile, dest_dir: Path) -> str:
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in ALLOWED:
        raise HTTPException(415, f"unsupported file type {suffix!r}; allowed: {sorted(ALLOWED)}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    safe = f"{len(list(dest_dir.iterdir())):02d}_{Path(upload.filename).name.replace(' ', '_')}"
    path = dest_dir / safe
    with path.open("wb") as fh:
        shutil.copyfileobj(upload.file, fh, length=1024 * 1024)
    if path.stat().st_size > MAX_FILE_MB * 1024 * 1024:
        path.unlink()
        raise HTTPException(413, f"file larger than {MAX_FILE_MB} MB")
    return str(path.resolve())


@app.get("/healthz")
def healthz(conn=Depends(db)):
    conn.execute("SELECT 1")
    return {"ok": True}


@app.post("/policies/{slug}", status_code=201)
def upload_policy(slug: str, file: UploadFile = File(...), title: str = Form(""), conn=Depends(db)):
    from docsentry.embeddings import build_embedder
    from docsentry.store.vectorstore import PgVectorStore, ingest_policy

    path = _save(file, UPLOAD_DIR.parent / "policies" / slug)
    embedder = build_embedder(settings)
    n = ingest_policy(PgVectorStore(settings.database_url, embedder), embedder, path, slug,
                      settings.chunking_strategy, title=title or slug)
    return {"slug": slug, "chunks": n, "strategy": settings.chunking_strategy, "embedder": embedder.name}


@app.post("/claims", status_code=202)
def submit_claim(
    files: list[UploadFile] = File(...),
    policy_slug: str = Form(...),
    policy_start_date: date = Form(...),
    prior_continuous_cover_months: int = Form(0),
    sum_insured: float = Form(500000),
    addons: str = Form("", description="comma-separated, e.g. ped_cover,maternity"),
    conn=Depends(db),
):
    if not conn.execute("SELECT 1 FROM policies WHERE slug=%s", (policy_slug,)).fetchone():
        raise HTTPException(404, f"unknown policy {policy_slug!r}; ingest it first")
    try:
        ctx = PolicyContext(policy_start_date=policy_start_date,
                            prior_continuous_cover_months=prior_continuous_cover_months, sum_insured=sum_insured,
                            addons=[a.strip() for a in addons.split(",") if a.strip()])
    except ValidationError as exc:
        raise HTTPException(422, exc.errors()) from exc
    claim_id = str(uuid.uuid4())
    paths = [_save(f, UPLOAD_DIR / claim_id) for f in files]
    queue.enqueue(conn, policy_slug, paths, json.loads(ctx.model_dump_json()), claim_id=claim_id)
    return {"claim_id": claim_id, "status": "queued", "files": len(paths)}


@app.get("/claims/{claim_id}")
def get_claim(claim_id: uuid.UUID, conn=Depends(db)):
    row = queue.get_claim(conn, str(claim_id))
    if not row:
        raise HTTPException(404, "claim not found")
    return row


@app.get("/claims")
def list_claims(status: str | None = None, route: str | None = None, limit: int = 100, conn=Depends(db)):
    return queue.list_claims(conn, status, route, min(limit, 500))


class ReviewIn(BaseModel):
    reviewer: str
    decision: Literal["approve", "reject"]
    notes: str = ""


@app.post("/claims/{claim_id}/review", status_code=201)
def review_claim(claim_id: uuid.UUID, body: ReviewIn, conn=Depends(db)):
    if not queue.get_claim(conn, str(claim_id)):
        raise HTTPException(404, "claim not found")
    queue.add_review(conn, str(claim_id), body.reviewer, body.decision, body.notes)
    return {"ok": True}


@app.get("/stats")
def get_stats(conn=Depends(db)):
    s = queue.stats(conn)
    done = sum(s["by_route"].values()) or 1
    s["automation_rate"] = round((s["by_route"].get("auto_approve", 0) + s["by_route"].get("auto_reject", 0)) / done, 3)
    return s


@app.get("/", response_class=HTMLResponse)
def ui():
    return resources.files("docsentry.api").joinpath("static/index.html").read_text()
