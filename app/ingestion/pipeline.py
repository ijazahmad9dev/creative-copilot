"""Background upload processing.

Jobs live in the `uploads` table (status/stage/progress), so the client can poll
GET /api/uploads/{id} and a server restart can resume unfinished work: `recover_incomplete()`
re-queues anything left in `queued`/`processing`. Chunks are written in a single transaction
at the end, so a document is either fully searchable (`ready`) or not at all.
"""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..config import cfg
from ..db import db
from ..embeddings import MissingApiKey, embed
from ..tracing import Tracer
from .chunking import Chunk, chunk_pdf_pages, chunk_text
from .extract import ExtractionError, extract_pdf, extract_text

log = logging.getLogger(__name__)
_executor: ThreadPoolExecutor | None = None


def _pool() -> ThreadPoolExecutor:
    global _executor
    if _executor is None:
        _executor = ThreadPoolExecutor(max_workers=cfg().worker_threads, thread_name_prefix="ingest")
    return _executor


def enqueue(upload_id: str) -> None:
    _pool().submit(process_upload, upload_id)


def recover_incomplete() -> int:
    with db() as conn:
        ids = [r["id"] for r in conn.execute("SELECT id FROM uploads WHERE status IN ('queued','processing')")]
    for uid in ids:
        _set(uid, status="queued", stage="re-queued after restart", progress=0)
        enqueue(uid)
    return len(ids)


def _set(upload_id: str, **fields) -> None:
    fields["updated_at"] = time.time()
    sets = ", ".join(f"{k}=?" for k in fields)
    with db() as conn:
        conn.execute(f"UPDATE uploads SET {sets} WHERE id=?", [*fields.values(), upload_id])


def _store(upload_id: str, chunks: list[Chunk], vecs: np.ndarray) -> None:
    with db() as conn:
        conn.execute("DELETE FROM chunks_fts WHERE upload_id=?", (upload_id,))
        conn.execute("DELETE FROM chunks WHERE upload_id=?", (upload_id,))
        for i, (c, v) in enumerate(zip(chunks, vecs)):
            cur = conn.execute(
                "INSERT INTO chunks (upload_id, ordinal, text, locator, page, embedding) VALUES (?,?,?,?,?,?)",
                (upload_id, i, c.text, c.locator, c.page, v.astype(np.float32).tobytes()))
            conn.execute("INSERT INTO chunks_fts (text, chunk_id, upload_id) VALUES (?,?,?)",
                         (c.text, cur.lastrowid, upload_id))


def process_upload(upload_id: str) -> None:
    with db() as conn:
        row = conn.execute("SELECT * FROM uploads WHERE id=?", (upload_id,)).fetchone()
    if row is None or row["status"] == "ready":
        return
    tracer = Tracer(upload_id=upload_id)
    path, kind, filename = Path(row["path"]), row["kind"], row["filename"]
    with tracer.span("upload", "process_upload",
                     input={"filename": filename, "kind": kind, "size_bytes": row["size_bytes"]}) as root:
        try:
            _set(upload_id, status="processing", stage="extracting", progress=5, error=None)
            if kind == "video":
                from .video import analyze_video
                chunks = analyze_video(path, filename, tracer, root.id, lambda s, p: _set(upload_id, stage=s, progress=p))
            else:
                with tracer.span("step", "extract", parent_id=root.id, input={"kind": kind}) as sp:
                    if kind == "pdf":
                        pages = extract_pdf(path)
                        sp.set_output({"pages": len(pages), "chars": sum(len(t) for _, t in pages)})
                    else:
                        text = extract_text(path)
                        sp.set_output({"chars": len(text)})
                _set(upload_id, stage="chunking", progress=20)
                with tracer.span("step", "chunk", parent_id=root.id) as sp:
                    chunks = chunk_pdf_pages(pages) if kind == "pdf" else chunk_text(text)
                    sp.set_output({"chunks": len(chunks)})
            if not chunks:
                raise ExtractionError("No text could be extracted from this file.")

            _set(upload_id, stage="embedding", progress=40)
            vecs = embed([c.text for c in chunks], "document", tracer=tracer, parent_id=root.id,
                         on_progress=lambda d, t: _set(upload_id, progress=40 + int(50 * d / t)))
            _set(upload_id, stage="indexing", progress=95)
            with tracer.span("step", "index", parent_id=root.id) as sp:
                _store(upload_id, chunks, vecs)
                sp.set_output({"chunks_indexed": len(chunks)})
            _set(upload_id, status="ready", stage="done", progress=100, chunk_count=len(chunks))
            root.set_output({"chunks": len(chunks)})
        except Exception as e:  # noqa: BLE001 - surfaced to the user via the status endpoint
            log.exception("upload %s failed", upload_id)
            msg = str(e) if isinstance(e, (ExtractionError, MissingApiKey)) else f"{type(e).__name__}: {e}"
            _set(upload_id, status="failed", stage="failed", error=msg[:500])
            root.set_error(msg[:500])
