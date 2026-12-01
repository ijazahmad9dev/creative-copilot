import time

import pytest
from fastapi.testclient import TestClient

from tests.fakes import ScriptedChatModel, ai

BRAND = (b"# Brand guide\n\n## Voice\n1. Never use ALL CAPS words in hooks.\n2. No exclamation marks in hooks.\n\n"
         b"## Claims\n3. No false urgency such as last chance.\n")


def wait_ready(client, uid, timeout=10):
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = client.get(f"/api/uploads/{uid}").json()
        if s["status"] in ("ready", "failed"):
            return s
        time.sleep(0.05)
    raise AssertionError("upload did not finish")


@pytest.fixture()
def client(monkeypatch):
    import app.api as api
    monkeypatch.setattr(api, "_graph", None)
    with TestClient(api.app) as c:
        yield c


def use_model(monkeypatch, responses):
    import app.api as api
    model = ScriptedChatModel(responses=responses, seen=[])
    monkeypatch.setattr("app.agent.graph.get_chat_model", lambda: model)
    monkeypatch.setattr(api, "_graph", None)
    return model


def test_upload_lifecycle_and_dedup(client):
    r = client.post("/api/uploads", files={"file": ("brand_guide.md", BRAND, "text/markdown")})
    assert r.status_code == 202
    uid = r.json()["id"]
    done = wait_ready(client, uid)
    assert done["status"] == "ready" and done["chunk_count"] >= 1 and done["progress"] == 100
    dup = client.post("/api/uploads", files={"file": ("copy.md", BRAND, "text/markdown")}).json()
    assert dup["id"] == uid and dup["deduplicated"] is True


def test_upload_validation(client):
    assert client.post("/api/uploads", files={"file": ("x.exe", b"abc", "application/octet-stream")}).status_code == 415
    assert client.post("/api/uploads", files={"file": ("e.txt", b"", "text/plain")}).status_code == 400


def test_failed_upload_reports_reason(client):
    uid = client.post("/api/uploads", files={"file": ("bad.pdf", b"not a pdf", "application/pdf")}).json()["id"]
    s = wait_ready(client, uid)
    assert s["status"] == "failed" and "PDF" in s["error"]


def test_retrieval_returns_citations(client):
    from app.retrieval import search
    uid = client.post("/api/uploads", files={"file": ("brand_guide.md", BRAND, "text/markdown")}).json()["id"]
    wait_ready(client, uid)
    hits = search("exclamation marks in hooks", top_k=3)
    assert hits and "exclamation" in hits[0].text and hits[0].citation.startswith("[brand_guide.md, line")


def test_chat_turn_uses_tools_traces_and_survives_restart(client, monkeypatch):
    uid = client.post("/api/uploads", files={"file": ("brand_guide.md", BRAND, "text/markdown")}).json()["id"]
    wait_ready(client, uid)
    model = use_model(monkeypatch, [
        ai(calls=[{"name": "query_ads", "args": {"order_by": "ctr", "limit": 5}, "id": "c1"},
                  {"name": "search_uploads", "args": {"query": "exclamation marks hooks"}, "id": "c2"}]),
        ai("Here are the answers."),
        ai(calls=[{"name": "query_ads", "args": {"ad_ids": ["AD-0001"], "order_by": "cpa", "direction": "asc"}, "id": "c3"}]),
        ai("AD-0001 has the lowest cost per purchase."),
    ])
    r1 = client.post("/api/chat", json={"message": "top ctr hooks vs brand guide?"}).json()
    cid = r1["conversation_id"]
    assert r1["answer"] == "Here are the answers."
    assert {c["name"] for c in r1["tool_calls"]} == {"query_ads", "search_uploads"}
    assert r1["sources"] and r1["sources"][0]["citation"].startswith("[brand_guide.md")
    assert r1["usage"]["llm_calls"] == 2 and r1["usage"]["input_tokens"] == 200 and r1["usage"]["cost_usd"] > 0

    # --- simulate a server restart: brand-new graph + checkpointer over the same sqlite file
    import app.api as api
    monkeypatch.setattr(api, "_graph", None)
    model.index = 2
    r2 = client.post("/api/chat", json={"message": "of those five, lowest cost per purchase?", "conversation_id": cid}).json()
    assert r2["answer"].startswith("AD-0001")
    # the model saw turn-1 history (incl. tool results) on turn 2 -> state really persisted
    last_prompt = model.seen[2]
    assert any("query_ads" in str(getattr(m, "name", "")) or getattr(m, "type", "") == "tool" for m in last_prompt)
    assert sum(getattr(m, "type", "") == "human" for m in last_prompt) == 2

    conv = client.get(f"/api/conversations/{cid}").json()
    assert [m["role"] for m in conv["messages"]] == ["user", "assistant", "user", "assistant"]
    assert conv["messages"][1]["trace_id"] == r1["trace_id"]
    assert conv["usage"]["turns"] == 2 and conv["usage"]["llm_calls"] == 4

    t = client.get(f"/api/traces/{r1['trace_id']}").json()
    kinds = {s["kind"] for s in t["spans"]}
    assert {"turn", "node", "llm", "tool", "retrieval", "embedding"} <= kinds
    llm = next(s for s in t["spans"] if s["kind"] == "llm")
    assert llm["input_tokens"] == 100 and llm["latency_ms"] >= 0 and llm["input"] and llm["output"]
    tool = next(s for s in t["spans"] if s["kind"] == "tool" and s["name"] == "query_ads")
    assert '"rows"' in tool["output"]
    retr = next(s for s in t["spans"] if s["kind"] == "retrieval")
    parent = next(s for s in t["spans"] if s["id"] == retr["parent_id"])
    assert parent["kind"] == "tool"  # retrieval/embedding nest under the tool call that triggered them


def test_dangling_tool_call_in_history_is_repaired(client, monkeypatch):
    from langchain_core.messages import HumanMessage
    from app.agent.graph import repair_history
    msgs = [HumanMessage("hi"), ai(calls=[{"name": "query_ads", "args": {}, "id": "x"}]), HumanMessage("again")]
    fixed = repair_history(msgs)
    assert [m.type for m in fixed] == ["human", "ai", "tool", "human"]


def test_agent_failure_is_reported_with_trace_id(client, monkeypatch):
    class Boom(ScriptedChatModel):
        def _generate(self, *a, **k):
            raise RuntimeError("quota exceeded")
    import app.api as api
    monkeypatch.setattr("app.agent.graph.get_chat_model", lambda: Boom(responses=[ai("x")], seen=[]))
    monkeypatch.setattr(api, "_graph", None)
    r = client.post("/api/chat", json={"message": "hello"})
    assert r.status_code == 502 and "quota exceeded" in r.json()["detail"]
    tid = r.json()["detail"].split("Trace: ")[1]
    t = client.get(f"/api/traces/{tid}").json()
    assert t["status"] == "error" and any("quota exceeded" in (s["error"] or "") for s in t["spans"])
