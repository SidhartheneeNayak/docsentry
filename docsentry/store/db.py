"""Postgres connection helpers."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from importlib import resources

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row


def connect(database_url: str) -> psycopg.Connection:
    # prepare_threshold=None: Supabase's transaction pooler (pgbouncer) can't handle prepared statements
    conn = psycopg.connect(database_url, row_factory=dict_row, autocommit=False, prepare_threshold=None)
    try:
        register_vector(conn)
    except psycopg.ProgrammingError:
        # extension not created yet (first run): init_db creates it, then we register
        conn.rollback()
    return conn


@contextmanager
def session(database_url: str) -> Iterator[psycopg.Connection]:
    conn = connect(database_url)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(database_url: str) -> None:
    sql = resources.files("docsentry.store").joinpath("schema.sql").read_text()
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute(sql)
