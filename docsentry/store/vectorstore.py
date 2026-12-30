"""Hybrid retrieval over policy chunks: dense vectors + keyword search, fused with RRF.

Why hybrid: insurance questions are full of exact tokens that embeddings blur - "Excl02",
"36 months", "cataract", "IFSC". Dense search finds paraphrases ("eye lens surgery" ->
cataract); keyword search nails exact terms. Reciprocal Rank Fusion merges the two ranked
lists without having to calibrate their incomparable scores:  score = sum(1 / (k + rank)).

Two interchangeable backends share one interface:
- PgVectorStore: pgvector cosine distance + Postgres full-text search (production path)
- InMemoryStore: pure-Python cosine + BM25 (tests, notebooks, quick ablations without a DB)
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Protocol

from docsentry.embeddings import Embedder
from docsentry.ingest.chunking import Chunk

RRF_K = 60
_WORD = re.compile(r"[a-z0-9]+")
_STOP = set(
    "a an and are as at be by for from has have in is it its of on or that the this to was were will with any "
    "shall under such which not no all may other than been being their there these those".split()
)


@dataclass
class Retrieved:
    chunk_id: str
    citation_id: str
    content: str
    page_start: int
    page_end: int
    clause_code: str | None
    score: float
    sources: dict[str, int] = field(default_factory=dict)  # {"dense": rank, "keyword": rank}


def rrf_fuse(rankings: dict[str, list[str]], k: int = RRF_K) -> list[tuple[str, float, dict[str, int]]]:
    scores: dict[str, float] = {}
    sources: dict[str, dict[str, int]] = {}
    for name, ids in rankings.items():
        for rank, cid in enumerate(ids, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            sources.setdefault(cid, {})[name] = rank
    return sorted(((cid, s, sources[cid]) for cid, s in scores.items()), key=lambda x: -x[1])


def _terms(text: str) -> list[str]:
    return [t for t in _WORD.findall(text.lower()) if t not in _STOP and len(t) > 1]


class VectorStore(Protocol):
    def upsert(self, policy_slug: str, chunks: list[Chunk], embeddings: list[list[float]]) -> None: ...
    def search(self, policy_slug: str, query: str, *, k: int, mode: str = "hybrid",
               strategy: str = "structure") -> list[Retrieved]: ...
    def get_by_citation(self, policy_slug: str, citation_id: str, strategy: str = "structure") -> list[Retrieved]: ...


# ----------------------------------------------------------------------------------------------
class InMemoryStore:
    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.rows: dict[tuple[str, str], list[tuple[Chunk, list[float]]]] = {}

    def upsert(self, policy_slug: str, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if not chunks:
            return
        self.rows[(policy_slug, chunks[0].strategy)] = list(zip(chunks, embeddings))

    def _dense(self, rows, qvec, n):
        def cos(v):
            return sum(a * b for a, b in zip(qvec, v))  # embeddings are L2-normalised
        return [c.chunk_id for c, _ in sorted(rows, key=lambda r: -cos(r[1]))[:n]]

    def _bm25(self, rows, query, n, k1=1.5, b=0.75):
        docs = [Counter(_terms(c.text)) for c, _ in rows]
        avgdl = sum(sum(d.values()) for d in docs) / max(1, len(docs))
        df = Counter(t for d in docs for t in d)
        q = _terms(query)
        scored = []
        for (c, _), d in zip(rows, docs):
            dl = sum(d.values())
            s = 0.0
            for t in q:
                if t in d:
                    idf = math.log(1 + (len(docs) - df[t] + 0.5) / (df[t] + 0.5))
                    s += idf * d[t] * (k1 + 1) / (d[t] + k1 * (1 - b + b * dl / avgdl))
            if s > 0:
                scored.append((c.chunk_id, s))
        return [cid for cid, _ in sorted(scored, key=lambda x: -x[1])[:n]]

    def search(self, policy_slug, query, *, k, mode="hybrid", strategy="structure"):
        rows = self.rows.get((policy_slug, strategy), [])
        by_id = {c.chunk_id: c for c, _ in rows}
        pool = max(k * 4, 20)
        rankings: dict[str, list[str]] = {}
        if mode in ("dense", "hybrid"):
            rankings["dense"] = self._dense(rows, self.embedder.embed_query(query), pool)
        if mode in ("keyword", "hybrid"):
            rankings["keyword"] = self._bm25(rows, query, pool)
        out = []
        for cid, score, src in rrf_fuse(rankings)[:k]:
            c = by_id[cid]
            out.append(Retrieved(cid, c.citation_id, c.text, c.page_start, c.page_end, c.clause_code, score, src))
        return out

    def get_by_citation(self, policy_slug, citation_id, strategy="structure"):
        rows = self.rows.get((policy_slug, strategy), [])
        return [Retrieved(c.chunk_id, c.citation_id, c.text, c.page_start, c.page_end, c.clause_code, 1.0,
                          {"anchored": 1}) for c, _ in rows if c.citation_id.lower() == citation_id.lower()]


# ----------------------------------------------------------------------------------------------
class PgVectorStore:
    def __init__(self, database_url: str, embedder: Embedder):
        from docsentry.store.db import connect

        self.embedder = embedder
        self.conn = connect(database_url)

    def ensure_policy(self, slug: str, title: str, source_path: str) -> None:
        self.conn.execute(
            "INSERT INTO policies (slug, title, source_path) VALUES (%s, %s, %s) "
            "ON CONFLICT (slug) DO UPDATE SET title = EXCLUDED.title, source_path = EXCLUDED.source_path",
            (slug, title, source_path),
        )
        self.conn.commit()

    def upsert(self, policy_slug, chunks, embeddings):
        import numpy as np

        if not chunks:
            return
        with self.conn.transaction():
            self.conn.execute(
                "DELETE FROM chunks WHERE policy_slug=%s AND strategy=%s AND embedder=%s",
                (policy_slug, chunks[0].strategy, self.embedder.name),
            )
            with self.conn.cursor() as cur:
                cur.executemany(
                    """INSERT INTO chunks (chunk_id, policy_slug, strategy, embedder, citation_id, section, title,
                         clause_code, page_start, page_end, body, content, embedding)
                       VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                    [
                        (f"{c.chunk_id}@{self.embedder.name}", policy_slug, c.strategy, self.embedder.name,
                         c.citation_id, c.section, c.title, c.clause_code, c.page_start, c.page_end, c.body,
                         c.text, np.array(e, dtype=np.float32))
                        for c, e in zip(chunks, embeddings)
                    ],
                )

    def search(self, policy_slug, query, *, k, mode="hybrid", strategy="structure"):
        import numpy as np

        pool = max(k * 4, 20)
        scope = (policy_slug, strategy, self.embedder.name)
        rankings: dict[str, list[str]] = {}
        rows_by_id: dict[str, dict] = {}
        cols = "chunk_id, citation_id, content, page_start, page_end, clause_code"
        if mode in ("dense", "hybrid"):
            qvec = np.array(self.embedder.embed_query(query), dtype=np.float32)
            rows = self.conn.execute(
                f"SELECT {cols} FROM chunks WHERE policy_slug=%s AND strategy=%s AND embedder=%s "
                f"ORDER BY embedding <=> %s LIMIT %s", (*scope, qvec, pool)).fetchall()
            rankings["dense"] = [r["chunk_id"] for r in rows]
            rows_by_id.update({r["chunk_id"]: r for r in rows})
        if mode in ("keyword", "hybrid"):
            terms = _terms(query)
            if terms:
                tsq = " | ".join(dict.fromkeys(terms))  # OR semantics; ranking does the rest
                rows = self.conn.execute(
                    f"SELECT {cols} FROM chunks WHERE policy_slug=%s AND strategy=%s AND embedder=%s "
                    f"AND tsv @@ to_tsquery('english', %s) "
                    f"ORDER BY ts_rank_cd(tsv, to_tsquery('english', %s)) DESC LIMIT %s",
                    (*scope, tsq, tsq, pool)).fetchall()
                rankings["keyword"] = [r["chunk_id"] for r in rows]
                rows_by_id.update({r["chunk_id"]: r for r in rows})
        self.conn.rollback()  # read-only; don't hold a transaction open
        out = []
        for cid, score, src in rrf_fuse(rankings)[:k]:
            r = rows_by_id[cid]
            out.append(Retrieved(cid.split("@")[0], r["citation_id"], r["content"], r["page_start"], r["page_end"],
                                 r["clause_code"], score, src))
        return out


    def get_by_citation(self, policy_slug, citation_id, strategy="structure"):
        rows = self.conn.execute(
            "SELECT chunk_id, citation_id, content, page_start, page_end, clause_code FROM chunks "
            "WHERE policy_slug=%s AND strategy=%s AND embedder=%s AND lower(citation_id)=lower(%s) ORDER BY chunk_id",
            (policy_slug, strategy, self.embedder.name, citation_id)).fetchall()
        self.conn.rollback()
        return [Retrieved(r["chunk_id"].split("@")[0], r["citation_id"], r["content"], r["page_start"], r["page_end"],
                          r["clause_code"], 1.0, {"anchored": 1}) for r in rows]


def ingest_policy(store: VectorStore, embedder: Embedder, path: str, slug: str, strategy: str,
                  title: str | None = None) -> int:
    from docsentry.ingest.chunking import chunk_policy

    chunks = chunk_policy(path, slug, strategy)
    if isinstance(store, PgVectorStore):
        store.ensure_policy(slug, title or slug, path)
    vecs = embedder.embed_documents([c.text for c in chunks])
    store.upsert(slug, chunks, vecs)
    return len(chunks)
