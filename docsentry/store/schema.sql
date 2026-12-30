-- DocSentry schema. Idempotent: safe to run on every start.
-- Works on plain Postgres 15+/16 with pgvector, docker-compose, and Supabase.

CREATE EXTENSION IF NOT EXISTS vector;

-- Policy wordings that claims are checked against.
CREATE TABLE IF NOT EXISTS policies (
    slug         TEXT PRIMARY KEY,
    title        TEXT NOT NULL,
    source_path  TEXT NOT NULL,
    ingested_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- One row per chunk. `strategy` lets several chunkings of the same policy coexist,
-- which is what the retrieval ablation compares.
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id     TEXT PRIMARY KEY,
    policy_slug  TEXT NOT NULL REFERENCES policies(slug) ON DELETE CASCADE,
    strategy     TEXT NOT NULL,
    embedder     TEXT NOT NULL,
    citation_id  TEXT NOT NULL,
    section      TEXT NOT NULL DEFAULT '',
    title        TEXT NOT NULL DEFAULT '',
    clause_code  TEXT,
    page_start   INT NOT NULL,
    page_end     INT NOT NULL,
    body         TEXT NOT NULL,
    content      TEXT NOT NULL,              -- breadcrumb + body (what was embedded)
    embedding    vector(384) NOT NULL,
    tsv          tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
);

CREATE INDEX IF NOT EXISTS chunks_scope_idx ON chunks (policy_slug, strategy, embedder);
CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv);
-- HNSW = approximate nearest neighbour index. Overkill for ~170 chunks (a seq scan is
-- faster at this size) but it is what keeps latency flat at millions of rows.
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);

-- Claims and their lifecycle. The job queue is just this table + SELECT ... FOR UPDATE SKIP LOCKED.
CREATE TABLE IF NOT EXISTS claims (
    claim_id        UUID PRIMARY KEY,
    policy_slug     TEXT NOT NULL REFERENCES policies(slug),
    status          TEXT NOT NULL DEFAULT 'queued',   -- queued|processing|done|failed
    attempts        INT  NOT NULL DEFAULT 0,
    files           JSONB NOT NULL,                   -- list of stored file paths
    policy_context  JSONB NOT NULL DEFAULT '{}',      -- policy start date, PED declared, add-ons...
    route           TEXT,                             -- auto_approve|auto_reject|human_review
    decision        TEXT,                             -- approve|reject|needs_review
    result          JSONB,
    error           TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    locked_at       TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS claims_status_idx ON claims (status, created_at);
CREATE INDEX IF NOT EXISTS claims_route_idx ON claims (route) WHERE route = 'human_review';

-- Human reviewer decisions = audit trail + future labelled data.
CREATE TABLE IF NOT EXISTS reviews (
    review_id   BIGSERIAL PRIMARY KEY,
    claim_id    UUID NOT NULL REFERENCES claims(claim_id) ON DELETE CASCADE,
    reviewer    TEXT NOT NULL,
    decision    TEXT NOT NULL CHECK (decision IN ('approve', 'reject')),
    notes       TEXT NOT NULL DEFAULT '',
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
