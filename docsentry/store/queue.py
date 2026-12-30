"""A durable job queue on Postgres - no Redis/SQS needed at this scale.

`SELECT ... FOR UPDATE SKIP LOCKED` lets any number of workers pull jobs concurrently without
two workers ever getting the same claim. A claim stuck in `processing` (worker crashed mid-job)
becomes visible again after a lease timeout, and gives up after MAX_ATTEMPTS. This is the same
pattern libraries like Oban, graphile-worker and pg-boss are built on.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

MAX_ATTEMPTS = 3
LEASE_MINUTES = 10


def enqueue(conn: psycopg.Connection, policy_slug: str, files: list[str], policy_context: dict,
            claim_id: str | None = None) -> str:
    claim_id = claim_id or str(uuid.uuid4())
    conn.execute(
        "INSERT INTO claims (claim_id, policy_slug, files, policy_context) VALUES (%s, %s, %s, %s)",
        (claim_id, policy_slug, Jsonb(files), Jsonb(policy_context)),
    )
    conn.commit()
    return claim_id


def claim_next(conn: psycopg.Connection) -> dict[str, Any] | None:
    row = conn.execute(
        f"""
        UPDATE claims SET status = 'processing', attempts = attempts + 1, locked_at = now(), updated_at = now()
        WHERE claim_id = (
            SELECT claim_id FROM claims
            WHERE status = 'queued'
               OR (status = 'processing' AND locked_at < now() - interval '{LEASE_MINUTES} minutes')
            ORDER BY created_at
            FOR UPDATE SKIP LOCKED
            LIMIT 1
        )
        RETURNING claim_id, policy_slug, files, policy_context, attempts
        """
    ).fetchone()
    conn.commit()
    return row


def complete(conn: psycopg.Connection, claim_id: str, result: dict[str, Any]) -> None:
    conn.execute(
        "UPDATE claims SET status='done', route=%s, decision=%s, result=%s, error=NULL, locked_at=NULL, "
        "updated_at=now() WHERE claim_id=%s",
        (result.get("route"), result.get("decision"), Jsonb(json.loads(json.dumps(result, default=str))), claim_id),
    )
    conn.commit()


def fail(conn: psycopg.Connection, claim_id: str, error: str) -> None:
    conn.execute(
        "UPDATE claims SET status = CASE WHEN attempts >= %s THEN 'failed' ELSE 'queued' END, "
        "error=%s, locked_at=NULL, updated_at=now() WHERE claim_id=%s",
        (MAX_ATTEMPTS, error[:2000], claim_id),
    )
    conn.commit()


def get_claim(conn: psycopg.Connection, claim_id: str) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM claims WHERE claim_id=%s", (claim_id,)).fetchone()
    if row:
        row["reviews"] = conn.execute(
            "SELECT reviewer, decision, notes, created_at FROM reviews WHERE claim_id=%s ORDER BY created_at",
            (claim_id,)).fetchall()
    conn.rollback()
    return row


def list_claims(conn: psycopg.Connection, status: str | None = None, route: str | None = None,
                limit: int = 100) -> list[dict[str, Any]]:
    rows = conn.execute(
        """SELECT c.claim_id, c.policy_slug, c.status, c.route, c.decision, c.created_at, c.updated_at, c.error,
                  c.result->'fields'->>'patient_name' AS patient_name,
                  c.result->'fields'->>'diagnosis' AS diagnosis,
                  c.result->'fields'->>'total_claimed_amount' AS amount,
                  c.result->'route_reasons' AS route_reasons,
                  (SELECT r.decision FROM reviews r WHERE r.claim_id=c.claim_id ORDER BY r.created_at DESC LIMIT 1)
                    AS human_decision
           FROM claims c
           WHERE (%(status)s::text IS NULL OR c.status=%(status)s) AND (%(route)s::text IS NULL OR c.route=%(route)s)
           ORDER BY c.created_at DESC LIMIT %(limit)s""",
        {"status": status, "route": route, "limit": limit}).fetchall()
    conn.rollback()
    return rows


def add_review(conn: psycopg.Connection, claim_id: str, reviewer: str, decision: str, notes: str) -> None:
    conn.execute("INSERT INTO reviews (claim_id, reviewer, decision, notes) VALUES (%s,%s,%s,%s)",
                 (claim_id, reviewer, decision, notes))
    conn.commit()


def stats(conn: psycopg.Connection) -> dict[str, Any]:
    by_status = {r["status"]: r["n"] for r in conn.execute(
        "SELECT status, count(*) AS n FROM claims GROUP BY status").fetchall()}
    by_route = {r["route"]: r["n"] for r in conn.execute(
        "SELECT route, count(*) AS n FROM claims WHERE route IS NOT NULL GROUP BY route").fetchall()}
    agg = conn.execute(
        """SELECT avg((result->'trace'->>'total_latency_ms')::float) AS avg_latency_ms,
                  avg((result->'trace'->>'cost_usd')::float) AS avg_cost_usd,
                  sum((result->'trace'->>'input_tokens')::bigint + (result->'trace'->>'output_tokens')::bigint)
                    AS total_tokens
           FROM claims WHERE status='done'""").fetchone()
    overrides = conn.execute(
        """SELECT count(*) AS reviewed,
                  count(*) FILTER (WHERE (c.decision='approve' AND r.decision='reject')
                                      OR (c.decision='reject' AND r.decision='approve')) AS overturned
           FROM reviews r JOIN claims c USING (claim_id)""").fetchone()
    conn.rollback()
    return {"by_status": by_status, "by_route": by_route, **(agg or {}), **(overrides or {})}
