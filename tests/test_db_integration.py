"""Postgres + pgvector integration tests. Run with DATABASE_URL set (docker compose up db)."""

import json
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.db


@pytest.fixture
def db_url():
    from docsentry.store.db import init_db

    url = os.environ["DATABASE_URL"]
    init_db(url)
    return url


@pytest.fixture
def pg_store(db_url):
    from docsentry.embeddings import HashingEmbedder
    from docsentry.store.vectorstore import PgVectorStore, ingest_policy

    from .conftest import POLICY

    e = HashingEmbedder()
    s = PgVectorStore(db_url, e)
    ingest_policy(s, e, POLICY, "icici-ghf", "structure", title="test")
    return s


def test_pg_hybrid_search_and_anchor(pg_store):
    res = pg_store.search("icici-ghf", "cataract surgery waiting period within first year", k=6)
    assert "Excl02" in [r.citation_id for r in res]
    assert pg_store.get_by_citation("icici-ghf", "Excl03")


def test_queue_skip_locked_gives_each_job_to_one_worker(db_url, pg_store):
    from docsentry.store import queue
    from docsentry.store.db import connect

    c1, c2 = connect(db_url), connect(db_url)
    c1.execute("DELETE FROM claims")
    c1.commit()
    ids = {queue.enqueue(c1, "icici-ghf", ["/x.pdf"], {"policy_start_date": "2025-01-01"}) for _ in range(3)}
    got = set()
    for conn in (c1, c2, c1, c2):
        job = queue.claim_next(conn)
        if job:
            got.add(str(job["claim_id"]))
    assert got == ids
    jid = next(iter(ids))
    queue.fail(c1, jid, "boom")
    assert queue.get_claim(c1, jid)["status"] == "queued"  # retried until MAX_ATTEMPTS


def test_api_end_to_end(db_url, pg_store, monkeypatch, tmp_path):
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path))
    import importlib

    from fastapi.testclient import TestClient

    import docsentry.api.app as app_mod

    importlib.reload(app_mod)
    from docsentry.config import get_settings
    from docsentry.worker import Worker

    gt = next(json.loads(ln) for ln in Path("data/eval/ground_truth.jsonl").read_text().splitlines()
              if json.loads(ln)["claim_id"] == "C013")
    with TestClient(app_mod.app) as client:
        files = [("files", (p.name, p.read_bytes(), "application/pdf"))
                 for p in sorted(Path("data/eval/claims/C013").glob("*.pdf"))]
        r = client.post("/claims", files=files,
                        data={"policy_slug": "icici-ghf", "policy_start_date": gt["policy_context"]["policy_start_date"]})
        assert r.status_code == 202, r.text
        cid = r.json()["claim_id"]
        w = Worker(get_settings())
        while w.run_once():
            pass
        body = client.get(f"/claims/{cid}").json()
        assert body["status"] == "done" and body["decision"] == "reject"
        assert client.post(f"/claims/{cid}/review", json={"reviewer": "t", "decision": "reject"}).status_code == 201
        assert client.get("/stats").json()["by_status"]["done"] >= 1
