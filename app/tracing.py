"""LLM observability, stored in SQLite (table `spans`).

Two ways spans get written:

* `Tracer.span(...)` - explicit context manager, used for the chat-turn root span, upload
  processing steps, embeddings, retrieval and the video-analysis call.
* `TraceHandler` - a LangChain callback attached to every graph invocation. It records each
  LangGraph node, LLM call and tool call with inputs, outputs, tokens, latency and cost,
  and nests them under the turn's root span.

A *trace* is one chat turn or one upload-processing attempt. Every span carries the
`conversation_id` (chat) or `upload_id` (ingestion), so cost and latency can be grouped by
conversation. Everything is queryable through /api/traces and rendered in the UI.
"""
from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from contextlib import contextmanager
from typing import Any, Iterator

from langchain_core.callbacks import BaseCallbackHandler

from .db import db
from .pricing import cost_usd

log = logging.getLogger(__name__)
MAX_FIELD = 12_000


def _clip(obj: Any) -> str | None:
    if obj is None:
        return None
    s = obj if isinstance(obj, str) else json.dumps(obj, default=str, ensure_ascii=False)
    return s if len(s) <= MAX_FIELD else s[:MAX_FIELD] + f"...[truncated {len(s) - MAX_FIELD} chars]"


def _write(row: dict) -> None:
    cols = ", ".join(row)
    marks = ", ".join("?" for _ in row)
    try:
        with db() as conn:
            conn.execute(f"INSERT OR REPLACE INTO spans ({cols}) VALUES ({marks})", list(row.values()))
    except Exception:  # observability must never break the product
        log.exception("failed to write span")


class SpanHandle:
    def __init__(self, tracer: "Tracer", kind: str, name: str, parent_id: str | None, input: Any, model: str | None):
        self.id = uuid.uuid4().hex[:16]
        self.tracer, self.kind, self.name, self.parent_id = tracer, kind, name, parent_id
        self.input, self.output, self.model = input, None, model
        self.input_tokens = self.output_tokens = 0
        self.cost = 0.0
        self.meta: dict[str, Any] = {}
        self.status, self.error = "ok", None

    def set_output(self, output: Any) -> None:
        self.output = output

    def set_meta(self, **kw: Any) -> None:
        self.meta.update(kw)

    def set_usage(self, input_tokens: int, output_tokens: int, *, estimated: bool = False) -> None:
        self.input_tokens, self.output_tokens = int(input_tokens), int(output_tokens)
        self.cost, known = cost_usd(self.model, self.input_tokens, self.output_tokens)
        if estimated:
            self.meta["tokens_estimated"] = True
        if not known:
            self.meta["cost_unknown_model"] = True

    def set_error(self, message: str) -> None:
        self.status, self.error = "error", message


class Tracer:
    def __init__(self, trace_id: str | None = None, *, conversation_id: str | None = None, upload_id: str | None = None):
        self.trace_id = trace_id or uuid.uuid4().hex
        self.conversation_id = conversation_id
        self.upload_id = upload_id

    @contextmanager
    def span(self, kind: str, name: str, *, parent_id: str | None = None, input: Any = None,
             model: str | None = None) -> Iterator[SpanHandle]:
        h = SpanHandle(self, kind, name, parent_id, input, model)
        t0 = time.time()
        try:
            yield h
        except BaseException as e:  # noqa: BLE001 - recorded then re-raised
            h.set_error(f"{type(e).__name__}: {e}")
            raise
        finally:
            self._write_handle(h, t0, time.time())

    def _write_handle(self, h: SpanHandle, t0: float, t1: float) -> None:
        _write(dict(
            id=h.id, trace_id=self.trace_id, parent_id=h.parent_id, conversation_id=self.conversation_id,
            upload_id=self.upload_id, kind=h.kind, name=h.name, status=h.status, started_at=t0,
            latency_ms=round((t1 - t0) * 1000, 1), input=_clip(h.input), output=_clip(h.output), model=h.model,
            input_tokens=h.input_tokens, output_tokens=h.output_tokens, cost_usd=h.cost, error=h.error,
            meta=json.dumps(h.meta, default=str) if h.meta else None,
        ))

    def write_raw(self, **row: Any) -> None:
        row.setdefault("trace_id", self.trace_id)
        row.setdefault("conversation_id", self.conversation_id)
        row.setdefault("upload_id", self.upload_id)
        _write(row)


# --------------------------------------------------------------------------- LangChain callback

def _msg_preview(m: Any, limit: int = 2000) -> dict:
    content = getattr(m, "content", m)
    if isinstance(content, list):
        content = " ".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    d: dict[str, Any] = {"role": getattr(m, "type", "message"), "content": str(content)[:limit]}
    calls = getattr(m, "tool_calls", None)
    if calls:
        d["tool_calls"] = [{"name": c.get("name"), "args": c.get("args")} for c in calls]
    return d


def _summarize_state(obj: Any) -> Any:
    """Graph state is huge (whole history); keep node inputs/outputs readable."""
    if isinstance(obj, dict) and "messages" in obj:
        msgs = obj["messages"]
        if not isinstance(msgs, list):
            msgs = [msgs]
        return {"n_messages": len(msgs), "last_messages": [_msg_preview(m, 1500) for m in msgs[-2:]]}
    return obj


class TraceHandler(BaseCallbackHandler):
    """Records graph nodes, LLM calls and tool calls. Span ids == LangChain run ids."""

    raise_error = False

    def __init__(self, tracer: Tracer, root_span_id: str):
        self.tracer, self.root = tracer, root_span_id
        self._parent: dict[str, str | None] = {}
        self._recorded: set[str] = set()
        self._open: dict[str, dict] = {}
        self._lock = threading.Lock()

    # -- helpers
    def _resolve_parent(self, parent_run_id: Any) -> str:
        p = str(parent_run_id) if parent_run_id else None
        while p and p not in self._recorded:  # skip un-recorded plumbing runs (RunnableSequence, ...)
            p = self._parent.get(p)
        return p or self.root

    def _link(self, run_id: Any, parent_run_id: Any) -> None:
        with self._lock:
            self._parent[str(run_id)] = str(parent_run_id) if parent_run_id else None

    def _start(self, run_id: Any, parent_run_id: Any, kind: str, name: str, input: Any, model: str | None = None) -> None:
        rid = str(run_id)
        with self._lock:
            self._parent[rid] = str(parent_run_id) if parent_run_id else None
            parent = self._resolve_parent(parent_run_id)
            self._recorded.add(rid)
            self._open[rid] = dict(id=rid, kind=kind, name=name, parent_id=parent, t0=time.time(),
                                   input=input, model=model)

    def _end(self, run_id: Any, *, output: Any = None, usage: tuple[int, int] | None = None,
             error: str | None = None, meta: dict | None = None) -> None:
        with self._lock:
            o = self._open.pop(str(run_id), None)
        if o is None:
            return
        t1 = time.time()
        in_tok, out_tok = usage or (0, 0)
        cost, known = cost_usd(o["model"], in_tok, out_tok) if usage else (0.0, True)
        meta = dict(meta or {})
        if usage and not known:
            meta["cost_unknown_model"] = True
        self.tracer.write_raw(
            id=o["id"], parent_id=o["parent_id"], kind=o["kind"], name=o["name"],
            status="error" if error else "ok", started_at=o["t0"], latency_ms=round((t1 - o["t0"]) * 1000, 1),
            input=_clip(o["input"]), output=_clip(output), model=o["model"], input_tokens=in_tok,
            output_tokens=out_tok, cost_usd=cost, error=error, meta=json.dumps(meta, default=str) if meta else None,
        )

    # -- graph / nodes
    def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None, tags=None, metadata=None, **kwargs):
        name = kwargs.get("name") or (serialized or {}).get("name") or "chain"
        node = (metadata or {}).get("langgraph_node")
        if node and name == node:
            self._start(run_id, parent_run_id, "node", node, _summarize_state(inputs))
        elif parent_run_id is None:
            self._start(run_id, parent_run_id, "graph", "langgraph", _summarize_state(inputs))
        else:
            self._link(run_id, parent_run_id)

    def on_chain_end(self, outputs, *, run_id, **kwargs):
        self._end(run_id, output=_summarize_state(outputs))

    def on_chain_error(self, error, *, run_id, **kwargs):
        self._end(run_id, error=f"{type(error).__name__}: {error}")

    # -- LLM
    def on_chat_model_start(self, serialized, messages, *, run_id, parent_run_id=None, tags=None, metadata=None, **kwargs):
        model = (metadata or {}).get("ls_model_name") or (kwargs.get("invocation_params") or {}).get("model")
        flat = messages[0] if messages else []
        self._start(run_id, parent_run_id, "llm", model or "chat_model", [_msg_preview(m, 3000) for m in flat], model)

    def on_llm_start(self, serialized, prompts, *, run_id, parent_run_id=None, metadata=None, **kwargs):
        self._start(run_id, parent_run_id, "llm", (metadata or {}).get("ls_model_name") or "llm", prompts,
                    (metadata or {}).get("ls_model_name"))

    def on_llm_end(self, response, *, run_id, **kwargs):
        gen = response.generations[0][0] if response.generations and response.generations[0] else None
        msg = getattr(gen, "message", None)
        um = getattr(msg, "usage_metadata", None) or {}
        in_tok, out_tok = int(um.get("input_tokens", 0)), int(um.get("output_tokens", 0))
        total = int(um.get("total_tokens", 0))
        extra = max(0, total - in_tok - out_tok)  # thinking tokens some providers report only in the total
        details = um.get("output_token_details") or {}
        meta = {"total_tokens": total, "reasoning_tokens": details.get("reasoning", 0) or extra}
        out = _msg_preview(msg) if msg is not None else (gen.text if gen else None)
        self._end(run_id, output=out, usage=(in_tok, out_tok + extra), meta=meta)

    def on_llm_error(self, error, *, run_id, **kwargs):
        self._end(run_id, error=f"{type(error).__name__}: {error}")

    # -- tools
    def on_tool_start(self, serialized, input_str, *, run_id, parent_run_id=None, inputs=None, **kwargs):
        name = kwargs.get("name") or (serialized or {}).get("name") or "tool"
        self._start(run_id, parent_run_id, "tool", name, inputs if inputs is not None else input_str)

    def on_tool_end(self, output, *, run_id, **kwargs):
        self._end(run_id, output=getattr(output, "content", output))

    def on_tool_error(self, error, *, run_id, **kwargs):
        self._end(run_id, error=f"{type(error).__name__}: {error}")


# --------------------------------------------------------------------------- queries

def get_trace(trace_id: str) -> dict | None:
    with db() as conn:
        rows = [dict(r) for r in conn.execute("SELECT * FROM spans WHERE trace_id=? ORDER BY started_at", (trace_id,))]
    if not rows:
        return None
    for r in rows:
        r["meta"] = json.loads(r["meta"]) if r["meta"] else {}
    root = next((r for r in rows if r["kind"] in ("turn", "upload")), rows[0])
    llm = [r for r in rows if r["kind"] in ("llm", "embedding")]
    return {
        "trace_id": trace_id, "name": root["name"], "status": "error" if any(r["status"] == "error" for r in rows) else "ok",
        "conversation_id": root["conversation_id"], "upload_id": root["upload_id"],
        "latency_ms": root["latency_ms"], "started_at": root["started_at"],
        "totals": {
            "llm_calls": sum(r["kind"] == "llm" for r in rows), "tool_calls": sum(r["kind"] == "tool" for r in rows),
            "input_tokens": sum(r["input_tokens"] for r in llm if r["kind"] == "llm"),
            "output_tokens": sum(r["output_tokens"] for r in llm if r["kind"] == "llm"),
            "embedding_tokens_est": sum(r["input_tokens"] for r in llm if r["kind"] == "embedding"),
            "cost_usd": round(sum(r["cost_usd"] for r in llm), 6),  # LLM + embedding calls
        },
        "spans": rows,
    }


def trace_totals(trace_id: str) -> dict:
    t = get_trace(trace_id)
    return t["totals"] | {"latency_ms": t["latency_ms"]} if t else {}


def conversation_usage(conversation_id: str) -> dict:
    with db() as conn:
        r = conn.execute(
            """SELECT COUNT(DISTINCT CASE WHEN kind='turn' THEN trace_id END) AS turns,
                      SUM(CASE WHEN kind='llm' THEN 1 ELSE 0 END) AS llm_calls,
                      COALESCE(SUM(CASE WHEN kind='llm' THEN input_tokens END),0) AS input_tokens,
                      COALESCE(SUM(CASE WHEN kind='llm' THEN output_tokens END),0) AS output_tokens,
                      COALESCE(SUM(cost_usd),0) AS cost_usd
               FROM spans WHERE conversation_id=? AND kind IN ('turn','llm','embedding')""", (conversation_id,)).fetchone()
    d = dict(r)
    d["llm_calls"] = d["llm_calls"] or 0
    d["cost_usd"] = round(d["cost_usd"], 6)
    return d


def list_traces(*, conversation_id: str | None = None, upload_id: str | None = None, limit: int = 50) -> list[dict]:
    q, params = "SELECT trace_id FROM spans WHERE kind IN ('turn','upload')", []
    if conversation_id:
        q += " AND conversation_id=?"; params.append(conversation_id)
    if upload_id:
        q += " AND upload_id=?"; params.append(upload_id)
    q += " ORDER BY started_at DESC LIMIT ?"; params.append(limit)
    with db() as conn:
        ids = [r["trace_id"] for r in conn.execute(q, params)]
    out = []
    for tid in ids:
        t = get_trace(tid)
        if t:
            t.pop("spans")
            out.append(t)
    return out
