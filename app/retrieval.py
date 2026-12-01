"""Hybrid retrieval over uploaded material: dense (Gemini embeddings, cosine) + keyword (SQLite
FTS5/BM25), fused with Reciprocal Rank Fusion. Every hit carries a citation locator."""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .db import db
from .embeddings import embed
from .tracing import Tracer

RRF_K = 60
CANDIDATES = 30


@dataclass
class Hit:
    chunk_id: int
    upload_id: str
    filename: str
    locator: str
    text: str
    vec_score: float
    fused_score: float

    @property
    def citation(self) -> str:
        return f"[{self.filename}, {self.locator}]"


def _fts_query(q: str) -> str:
    toks = re.findall(r"\w{2,}", q.lower())[:24]
    return " OR ".join(f'"{t}"' for t in toks)


def ready_uploads(filename: str | None = None) -> list[dict]:
    sql, params = "SELECT id, filename, kind FROM uploads WHERE status='ready'", []
    if filename:
        sql += " AND LOWER(filename) LIKE ?"
        params.append(f"%{filename.lower()}%")
    with db() as conn:
        return [dict(r) for r in conn.execute(sql + " ORDER BY created_at", params)]


def search(query: str, *, filename: str | None = None, top_k: int = 8, tracer: Tracer | None = None,
           parent_id: str | None = None) -> list[Hit]:
    top_k = max(1, min(int(top_k), 20))
    uploads = ready_uploads(filename)
    if not uploads:
        return []
    ids = [u["id"] for u in uploads]
    names = {u["id"]: u["filename"] for u in uploads}
    marks = ",".join("?" * len(ids))

    def run() -> tuple[list[Hit], dict]:
        with db() as conn:
            rows = conn.execute(f"SELECT id, upload_id, text, locator, embedding FROM chunks WHERE upload_id IN ({marks})", ids).fetchall()
            fts_ids: list[int] = []
            fq = _fts_query(query)
            if fq:
                fts_ids = [int(r["chunk_id"]) for r in conn.execute(
                    f"SELECT chunk_id FROM chunks_fts WHERE chunks_fts MATCH ? AND upload_id IN ({marks}) "
                    f"ORDER BY rank LIMIT {CANDIDATES}", [fq, *ids])]
        if not rows:
            return [], {"chunks_searched": 0}
        mat = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
        q = embed([query], "query", tracer=tracer, parent_id=parent_id)[0]
        sims = mat @ q
        order = np.argsort(-sims)[:CANDIDATES]
        fused: dict[int, float] = {}
        for rank, idx in enumerate(order):
            fused[rows[idx]["id"]] = fused.get(rows[idx]["id"], 0) + 1 / (RRF_K + rank + 1)
        for rank, cid in enumerate(fts_ids):
            fused[cid] = fused.get(cid, 0) + 1 / (RRF_K + rank + 1)
        by_id = {r["id"]: (r, float(sims[i])) for i, r in enumerate(rows)}
        best = sorted(fused, key=fused.get, reverse=True)[:top_k]
        hits = [Hit(cid, by_id[cid][0]["upload_id"], names[by_id[cid][0]["upload_id"]], by_id[cid][0]["locator"],
                    by_id[cid][0]["text"], round(by_id[cid][1], 3), round(fused[cid], 5)) for cid in best]
        return hits, {"chunks_searched": len(rows), "keyword_matches": len(fts_ids)}

    if tracer is None:
        return run()[0]
    with tracer.span("retrieval", "hybrid_search", parent_id=parent_id,
                     input={"query": query, "filename": filename, "top_k": top_k}) as sp:
        hits, stats = run()
        sp.set_meta(**stats)
        sp.set_output([{"citation": h.citation, "vec_score": h.vec_score, "fused": h.fused_score} for h in hits])
        return hits
