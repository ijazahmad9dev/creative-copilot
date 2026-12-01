"""The two tools the agent can call. Both return compact, citation-ready text."""
from __future__ import annotations

import json
from typing import Literal

from langchain_core.callbacks import Callbacks
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from .. import ads as ads_mod
from ..retrieval import ready_uploads, search
from ..db import db
from ..tracing import Tracer


class QueryAdsInput(BaseModel):
    ad_ids: list[str] | None = Field(None, description="Restrict to these ad ids, e.g. ['AD-0012']. Use for follow-ups.")
    campaign: str | None = Field(None, description="Case-insensitive substring of the campaign name")
    format: Literal["video", "image"] | None = Field(None, description="Only video or only image ads")
    launched_from: str | None = Field(None, description="Earliest launch date, YYYY-MM-DD (inclusive)")
    launched_to: str | None = Field(None, description="Latest launch date, YYYY-MM-DD (inclusive)")
    group_by: Literal["none", "campaign", "format", "cta"] = Field(
        "none", description="'none' = one row per ad. Otherwise aggregate rows per campaign/format/cta.")
    order_by: Literal["roas", "ctr", "cpa", "cvr", "cpc", "spend", "impressions", "clicks", "purchases",
                      "revenue", "n_ads", "launched_on"] = Field(
        "roas", description="Metric to sort by. cpa = cost per purchase (lower is better, so use direction='asc').")
    direction: Literal["asc", "desc"] = Field("desc", description="Sort direction")
    limit: int = Field(10, ge=1, le=50, description="Max rows to return (top-N). Totals always cover all matched ads.")


@tool("query_ads", args_schema=QueryAdsInput)
def query_ads(ad_ids=None, campaign=None, format=None, launched_from=None, launched_to=None, group_by="none",
              order_by="roas", direction="desc", limit=10) -> str:
    """Query the ad-performance table. Filters, ranks and aggregates in SQL and returns exact computed metrics
    (roas, ctr_pct, cpa = cost per purchase, cvr_pct, cpc, spend, revenue...). Use this for ANY question about ad
    numbers, rankings, comparisons or hooks/CTAs of specific ads. Money is in PKR."""
    try:
        result = ads_mod.query_ads(ad_ids=ad_ids, campaign=campaign, format=format, launched_from=launched_from,
                                   launched_to=launched_to, group_by=group_by, order_by=order_by,
                                   direction=direction, limit=limit)
    except ValueError as e:
        return f"ERROR: {e}"
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))


@tool("search_uploads", response_format="content_and_artifact")
def search_uploads(query: str, filename: str | None = None, top_k: int = 8,
                   config: RunnableConfig = None, callbacks: Callbacks = None) -> tuple[str, list[dict]]:
    """Search the user's uploaded material (PDF/text documents and analysed videos) and return the most relevant
    passages, each with a citation to cite verbatim.

    Args:
        query: What to look for, phrased as a topic or question (e.g. "rules about exclamation marks in hooks").
        filename: Optional substring of a file name to search only that upload (e.g. "brand_guide").
        top_k: Number of passages (1-20). Use 15-20 to summarise a whole document or video.
    """
    conf = (config or {}).get("configurable", {})
    tracer = Tracer(conf["trace_id"], conversation_id=conf.get("conversation_id")) if conf.get("trace_id") else None
    # `callbacks` is the child manager of this tool run, so its parent_run_id is the tool span (nesting in traces)
    parent = getattr(callbacks, "parent_run_id", None)
    hits = search(query, filename=filename, top_k=top_k, tracer=tracer, parent_id=str(parent) if parent else None)
    if not hits:
        if ready_uploads(filename):
            return "No passages found.", []
        with db() as conn:
            rows = conn.execute("SELECT filename, status FROM uploads").fetchall()
        state = "; ".join(f"{r['filename']}: {r['status']}" for r in rows) or "nothing has been uploaded"
        return f"No processed upload matches (filter={filename!r}). Upload state: {state}.", []
    body = "\n\n".join(f"[{i}] {h.citation} (similarity {h.vec_score:.2f})\n{h.text}" for i, h in enumerate(hits, 1))
    header = (f"{len(hits)} passages, best first. Cite as shown in each header. If none of them answer the question, "
              f"say the material does not cover it.\n\n")
    artifact = [{"citation": h.citation, "filename": h.filename, "locator": h.locator, "score": h.vec_score,
                 "snippet": h.text[:300]} for h in hits]
    return header + body, artifact


TOOLS = [query_ads, search_uploads]
