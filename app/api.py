"""HTTP API + static UI. Run: uvicorn app.api:app"""
from __future__ import annotations

import hashlib
import logging
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import BaseModel, Field

from . import tracing
from .agent.graph import build_graph, make_checkpointer, text_of
from .config import cfg
from .db import db, init_db
from .ingestion.pipeline import enqueue, recover_incomplete
from .seed import seed
from .tracing import Tracer, TraceHandler

log = logging.getLogger("creative_copilot")
KIND_BY_EXT = {".pdf": "pdf", ".txt": "text", ".md": "text", ".markdown": "text",
               ".mp4": "video", ".mov": "video", ".webm": "video", ".mpeg": "video", ".mpg": "video", ".avi": "video"}
STATIC = Path(__file__).resolve().parent.parent / "static"

_graph = None
_graph_lock = threading.Lock()
_conv_locks: dict[str, threading.Lock] = {}


def get_graph():
    """Built lazily so the server (and upload UI) starts even before an API key is configured."""
    global _graph
    with _graph_lock:
        if _graph is None:
            if not cfg().google_api_key and not _model_overridden():
                raise HTTPException(503, "GOOGLE_API_KEY is not set. Add it to .env and restart.")
            _graph = build_graph(make_checkpointer())
        return _graph


def _model_overridden() -> bool:  # tests monkeypatch app.agent.graph.get_chat_model
    from .agent import graph as g
    return g.get_chat_model.__module__ != "app.llm"


@asynccontextmanager
async def lifespan(_: FastAPI):
    logging.basicConfig(level=logging.INFO)
    init_db()
    n = seed()
    if n:
        log.info("seeded %d ads", n)
    resumed = recover_incomplete()
    if resumed:
        log.info("re-queued %d unfinished uploads", resumed)
    yield


app = FastAPI(title="Creative Copilot", lifespan=lifespan)


# ----------------------------------------------------------------------------- uploads

def _upload_json(row) -> dict:
    d = dict(row)
    d.pop("path", None)
    d.pop("sha256", None)
    return d


@app.post("/api/uploads", status_code=202)
def upload_file(file: UploadFile = File(...)):
    name = re.sub(r"[^\w.\- ]", "_", Path(file.filename or "upload").name)[:120] or "upload"
    kind = KIND_BY_EXT.get(Path(name).suffix.lower())
    if not kind:
        raise HTTPException(415, f"Unsupported file type. Allowed: {', '.join(sorted(KIND_BY_EXT))}")
    upload_id = uuid.uuid4().hex[:12]
    dest = cfg().upload_dir / f"{upload_id}_{name}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    limit, size, sha = cfg().max_upload_mb * 1024 * 1024, 0, hashlib.sha256()
    with open(dest, "wb") as out:
        while chunk := file.file.read(1 << 20):
            size += len(chunk)
            if size > limit:
                out.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(413, f"File larger than {cfg().max_upload_mb} MB")
            sha.update(chunk)
            out.write(chunk)
    if size == 0:
        dest.unlink(missing_ok=True)
        raise HTTPException(400, "File is empty")
    digest = sha.hexdigest()
    with db() as conn:
        dup = conn.execute("SELECT * FROM uploads WHERE sha256=? AND status!='failed'", (digest,)).fetchone()
        if dup:
            dest.unlink(missing_ok=True)
            return {**_upload_json(dup), "deduplicated": True}
        now = time.time()
        conn.execute("INSERT INTO uploads (id, filename, kind, sha256, size_bytes, path, status, stage, progress, created_at, updated_at)"
                     " VALUES (?,?,?,?,?,?, 'queued', 'queued', 0, ?, ?)",
                     (upload_id, name, kind, digest, size, str(dest), now, now))
        row = conn.execute("SELECT * FROM uploads WHERE id=?", (upload_id,)).fetchone()
    enqueue(upload_id)
    return _upload_json(row)


@app.get("/api/uploads")
def list_uploads():
    with db() as conn:
        return [_upload_json(r) for r in conn.execute("SELECT * FROM uploads ORDER BY created_at DESC")]


@app.get("/api/uploads/{upload_id}")
def get_upload(upload_id: str):
    with db() as conn:
        row = conn.execute("SELECT * FROM uploads WHERE id=?", (upload_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Upload not found")
    return _upload_json(row)


# ----------------------------------------------------------------------------- chat

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    conversation_id: str | None = Field(None, pattern=r"^[\w-]{1,64}$")


def _turn_artifacts(messages: list) -> tuple[list[dict], list[dict]]:
    """Tool calls and cited sources produced during the latest turn (messages after the last human message)."""
    idx = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=-1)
    calls, sources = [], []
    for m in messages[idx + 1:]:
        if isinstance(m, AIMessage):
            calls += [{"name": c["name"], "args": c["args"]} for c in m.tool_calls]
        elif isinstance(m, ToolMessage) and isinstance(m.artifact, list):
            sources += m.artifact
    return calls, sources


@app.post("/api/chat")
def chat(req: ChatRequest):
    graph = get_graph()
    conv_id = req.conversation_id or uuid.uuid4().hex[:12]
    now = time.time()
    with db() as conn:
        if not conn.execute("SELECT 1 FROM conversations WHERE id=?", (conv_id,)).fetchone():
            conn.execute("INSERT INTO conversations (id, title, created_at, updated_at) VALUES (?,?,?,?)",
                         (conv_id, req.message.strip()[:60], now, now))
    lock = _conv_locks.setdefault(conv_id, threading.Lock())
    trace_id = uuid.uuid4().hex
    tracer = Tracer(trace_id, conversation_id=conv_id)
    with lock:  # one in-flight turn per conversation keeps checkpoint history consistent
        try:
            with tracer.span("turn", "chat_turn", input=req.message) as root:
                config = {
                    "configurable": {"thread_id": conv_id, "trace_id": trace_id, "conversation_id": conv_id},
                    "callbacks": [TraceHandler(tracer, root.id)],
                    "recursion_limit": cfg().recursion_limit,
                    "run_name": "creative_copilot_turn",
                }
                result = graph.invoke({"messages": [HumanMessage(req.message, additional_kwargs={"trace_id": trace_id})]}, config)
                answer = next((text_of(m) for m in reversed(result["messages"])
                               if isinstance(m, AIMessage) and not m.tool_calls and text_of(m).strip()), "")
                if not answer:
                    answer = "I couldn't produce an answer for that. Please try rephrasing."
                root.set_output(answer)
        except HTTPException:
            raise
        except Exception as e:  # noqa: BLE001
            log.exception("chat turn failed (trace %s)", trace_id)
            raise HTTPException(502, f"The agent failed: {type(e).__name__}: {str(e)[:300]}. Trace: {trace_id}") from e
    with db() as conn:
        conn.execute("UPDATE conversations SET updated_at=? WHERE id=?", (time.time(), conv_id))
    calls, sources = _turn_artifacts(result["messages"])
    return {"conversation_id": conv_id, "answer": answer, "trace_id": trace_id, "tool_calls": calls,
            "sources": sources, "usage": tracing.trace_totals(trace_id),
            "conversation_usage": tracing.conversation_usage(conv_id)}


@app.get("/api/conversations")
def list_conversations():
    with db() as conn:
        rows = [dict(r) for r in conn.execute("SELECT * FROM conversations ORDER BY updated_at DESC LIMIT 100")]
    return rows


@app.get("/api/conversations/{conv_id}")
def get_conversation(conv_id: str):
    with db() as conn:
        conv = conn.execute("SELECT * FROM conversations WHERE id=?", (conv_id,)).fetchone()
    if not conv:
        raise HTTPException(404, "Conversation not found")
    state = get_graph().get_state({"configurable": {"thread_id": conv_id}})
    out, trace_id, tools = [], None, []
    for m in state.values.get("messages", []):
        if isinstance(m, HumanMessage):
            trace_id, tools = m.additional_kwargs.get("trace_id"), []
            out.append({"role": "user", "content": text_of(m), "trace_id": trace_id})
        elif isinstance(m, AIMessage):
            tools += [c["name"] for c in m.tool_calls]
            if not m.tool_calls and text_of(m).strip():
                out.append({"role": "assistant", "content": text_of(m), "trace_id": trace_id, "tools": tools})
    return {**dict(conv), "messages": out, "usage": tracing.conversation_usage(conv_id)}


# ----------------------------------------------------------------------------- observability

@app.get("/api/traces")
def traces(conversation_id: str | None = None, upload_id: str | None = None, limit: int = 50):
    return tracing.list_traces(conversation_id=conversation_id, upload_id=upload_id, limit=min(limit, 200))


@app.get("/api/traces/{trace_id}")
def trace(trace_id: str):
    t = tracing.get_trace(trace_id)
    if not t:
        raise HTTPException(404, "Trace not found")
    return t


@app.get("/api/health")
def health():
    return {"status": "ok", "llm_model": cfg().llm_model, "embedding_model": cfg().embedding_model,
            "api_key_configured": bool(cfg().google_api_key)}


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")
