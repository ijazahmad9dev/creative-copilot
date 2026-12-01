"""Run the evaluation set against a running server.

    python -m evals.run                       # all 10 questions
    python -m evals.run --only 3,4            # subset
    python -m evals.run --base-url http://host:8000

Uploads samples/brand_guide.pdf (deduplicated by content hash), waits until processed, asks each
question (questions in one group share a conversation so follow-ups work), checks the answer, prints
a report with latency / tokens / cost per question and a trace id you can open in the UI, and writes
evals/results/latest.json + latest.md. Exit code is 1 if the pass rate is below --min-pass.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import httpx

from .questions import build

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--only", default="")
    ap.add_argument("--min-pass", type=float, default=0.8)
    ap.add_argument("--sleep", type=float, default=1.0, help="seconds between questions (free-tier rate limits)")
    args = ap.parse_args()
    only = {int(x) for x in args.only.split(",") if x}

    client = httpx.Client(base_url=args.base_url, timeout=180)
    health = client.get("/api/health").json()
    if not health["api_key_configured"]:
        print("GOOGLE_API_KEY is not configured on the server.")
        return 2

    pdf = ROOT / "samples" / "brand_guide.pdf"
    up = client.post("/api/uploads", files={"file": (pdf.name, pdf.read_bytes(), "application/pdf")}).json()
    t0 = time.time()
    while up["status"] not in ("ready", "failed") and time.time() - t0 < 180:
        time.sleep(1)
        up = client.get(f"/api/uploads/{up['id']}").json()
    if up["status"] != "ready":
        print("Sample upload failed:", up.get("error"))
        return 2
    print(f"Uploaded {pdf.name}: {up['chunk_count']} chunks (model: {health['llm_model']})\n")

    convs: dict[str, str] = {}
    results = []
    for q in build():
        if only and q.id not in only:
            continue
        t = time.time()
        try:
            r = client.post("/api/chat", json={"message": q.text, **({"conversation_id": convs[q.group]} if q.group in convs else {})})
            r.raise_for_status()
            data = r.json()
            convs[q.group] = data["conversation_id"]
            ok, why = q.check(data)
            usage = data["usage"]
            res = dict(id=q.id, question=q.text, expected=q.expected, passed=bool(ok), detail=why, answer=data["answer"],
                       tools=[c["name"] for c in data["tool_calls"]], trace_id=data["trace_id"], latency_s=round(time.time() - t, 2),
                       llm_calls=usage.get("llm_calls"), input_tokens=usage.get("input_tokens"),
                       output_tokens=usage.get("output_tokens"), cost_usd=usage.get("cost_usd"))
        except Exception as e:  # noqa: BLE001
            res = dict(id=q.id, question=q.text, expected=q.expected, passed=False, detail=f"request failed: {e}",
                       answer="", tools=[], trace_id=None, latency_s=round(time.time() - t, 2),
                       llm_calls=0, input_tokens=0, output_tokens=0, cost_usd=0)
        results.append(res)
        print(f"{'PASS' if res['passed'] else 'FAIL'}  Q{q.id:<2} {res['latency_s']:>5}s  ${res['cost_usd'] or 0:.4f}  tools={res['tools']}  {res['detail']}")
        time.sleep(args.sleep)

    n_pass = sum(r["passed"] for r in results)
    rate = n_pass / len(results) if results else 0
    total_cost = sum(r["cost_usd"] or 0 for r in results)
    print(f"\n{n_pass}/{len(results)} passed ({rate:.0%}); avg latency {sum(r['latency_s'] for r in results) / max(1, len(results)):.1f}s; "
          f"avg cost/turn ${total_cost / max(1, len(results)):.4f}")

    out = ROOT / "evals" / "results"
    out.mkdir(exist_ok=True)
    (out / "latest.json").write_text(json.dumps({"model": health["llm_model"], "pass_rate": rate, "results": results}, indent=2))
    lines = [f"# Eval run ({health['llm_model']}) - {n_pass}/{len(results)} passed\n", "| # | pass | latency | cost | tools | expected | detail | trace |", "|---|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r['id']} | {'yes' if r['passed'] else '**NO**'} | {r['latency_s']}s | ${r['cost_usd'] or 0:.4f} | {', '.join(r['tools'])} | {r['expected']} | {r['detail']} | `{r['trace_id']}` |")
    (out / "latest.md").write_text("\n".join(lines) + "\n")
    return 0 if rate >= args.min_pass else 1


if __name__ == "__main__":
    sys.exit(main())
