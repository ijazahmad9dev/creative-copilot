"""SQLite access. One short-lived connection per operation (WAL mode), so threads never share one."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from typing import Iterator

from .config import cfg

SCHEMA = """
CREATE TABLE IF NOT EXISTS ads (
    ad_id        TEXT PRIMARY KEY,
    ad_name      TEXT NOT NULL,
    campaign     TEXT NOT NULL,
    format       TEXT NOT NULL CHECK (format IN ('video','image')),
    duration_s   INTEGER,
    hook         TEXT NOT NULL,
    cta          TEXT NOT NULL,
    launched_on  TEXT NOT NULL,            -- ISO date
    spend        INTEGER NOT NULL CHECK (spend > 0),     -- PKR
    impressions  INTEGER NOT NULL CHECK (impressions >= 0),
    clicks       INTEGER NOT NULL CHECK (clicks >= 0 AND clicks <= impressions),
    purchases    INTEGER NOT NULL CHECK (purchases >= 0 AND purchases <= clicks),
    revenue      INTEGER NOT NULL CHECK (revenue >= 0),  -- PKR
    CHECK (format = 'video' OR duration_s IS NULL)
);

CREATE TABLE IF NOT EXISTS uploads (
    id          TEXT PRIMARY KEY,
    filename    TEXT NOT NULL,
    kind        TEXT NOT NULL,             -- pdf | text | video
    sha256      TEXT NOT NULL,
    size_bytes  INTEGER NOT NULL,
    path        TEXT NOT NULL,
    status      TEXT NOT NULL,             -- queued | processing | ready | failed
    stage       TEXT,
    progress    INTEGER NOT NULL DEFAULT 0,
    error       TEXT,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    created_at  REAL NOT NULL,
    updated_at  REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    upload_id  TEXT NOT NULL REFERENCES uploads(id) ON DELETE CASCADE,
    ordinal    INTEGER NOT NULL,
    text       TEXT NOT NULL,
    locator    TEXT NOT NULL,              -- "p.2", "lines 10-24", "00:12-00:18"
    page       INTEGER,
    embedding  BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_upload ON chunks(upload_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, chunk_id UNINDEXED, upload_id UNINDEXED);

CREATE TABLE IF NOT EXISTS conversations (
    id         TEXT PRIMARY KEY,
    title      TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS spans (
    id              TEXT PRIMARY KEY,
    trace_id        TEXT NOT NULL,
    parent_id       TEXT,
    conversation_id TEXT,
    upload_id       TEXT,
    kind            TEXT NOT NULL,         -- turn | graph | node | llm | tool | retrieval | embedding | upload | step
    name            TEXT NOT NULL,
    status          TEXT NOT NULL,         -- ok | error
    started_at      REAL NOT NULL,
    latency_ms      REAL NOT NULL,
    input           TEXT,
    output          TEXT,
    model           TEXT,
    input_tokens    INTEGER NOT NULL DEFAULT 0,
    output_tokens   INTEGER NOT NULL DEFAULT 0,
    cost_usd        REAL NOT NULL DEFAULT 0,
    error           TEXT,
    meta            TEXT
);
CREATE INDEX IF NOT EXISTS idx_spans_trace ON spans(trace_id);
CREATE INDEX IF NOT EXISTS idx_spans_conv ON spans(conversation_id);
CREATE INDEX IF NOT EXISTS idx_spans_upload ON spans(upload_id);
"""


def connect() -> sqlite3.Connection:
    cfg().data_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(cfg().db_path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


@contextmanager
def db() -> Iterator[sqlite3.Connection]:
    conn = connect()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    cfg().upload_dir.mkdir(parents=True, exist_ok=True)
    with db() as conn:
        conn.executescript(SCHEMA)
