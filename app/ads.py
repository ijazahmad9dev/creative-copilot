"""Ad-performance queries. ALL numbers the agent reports come from here (SQL), never from the LLM.

Ratios are computed from summed numerators/denominators (e.g. ROAS = SUM(revenue)/SUM(spend)),
so grouped results are correct weighted figures, not averages of per-ad ratios.
"""
from __future__ import annotations

from datetime import date
from typing import Any

from .db import db

RATIOS = {
    "roas": "1.0 * SUM(revenue) / NULLIF(SUM(spend), 0)",
    "ctr": "1.0 * SUM(clicks) / NULLIF(SUM(impressions), 0)",
    "cpa": "1.0 * SUM(spend) / NULLIF(SUM(purchases), 0)",       # cost per purchase
    "cvr": "1.0 * SUM(purchases) / NULLIF(SUM(clicks), 0)",      # purchases per click
    "cpc": "1.0 * SUM(spend) / NULLIF(SUM(clicks), 0)",
}
SUMS = {"spend": "SUM(spend)", "impressions": "SUM(impressions)", "clicks": "SUM(clicks)",
        "purchases": "SUM(purchases)", "revenue": "SUM(revenue)"}
GROUPS = {"none": None, "campaign": "campaign", "format": "format", "cta": "cta"}
AD_COLS = "ad_id, ad_name, campaign, format, duration_s, hook, cta, launched_on"


def _iso(d: str | None, label: str) -> str | None:
    if not d:
        return None
    try:
        return date.fromisoformat(d).isoformat()
    except ValueError:
        raise ValueError(f"{label} must be YYYY-MM-DD, got {d!r}") from None


def _ratio(num: float | None, den: float | None) -> float | None:
    return None if not den else num / den


def query_ads(*, ad_ids: list[str] | None = None, campaign: str | None = None, format: str | None = None,
              launched_from: str | None = None, launched_to: str | None = None, group_by: str = "none",
              order_by: str = "roas", direction: str = "desc", limit: int = 10) -> dict[str, Any]:
    if group_by not in GROUPS:
        raise ValueError(f"group_by must be one of {list(GROUPS)}")
    allowed_order = set(RATIOS) | set(SUMS) | {"n_ads"} | ({"launched_on"} if group_by == "none" else set())
    if order_by not in allowed_order:
        raise ValueError(f"order_by must be one of {sorted(allowed_order)} for group_by={group_by!r}")
    if direction.lower() not in ("asc", "desc"):
        raise ValueError("direction must be 'asc' or 'desc'")
    if format is not None and format not in ("video", "image"):
        raise ValueError("format must be 'video' or 'image'")
    limit = max(1, min(int(limit), 50))

    where, params = [], []
    if ad_ids:
        where.append(f"ad_id IN ({','.join('?' * len(ad_ids))})")
        params += [a.strip().upper() for a in ad_ids]
    if campaign:
        where.append("LOWER(campaign) LIKE ?")
        params.append(f"%{campaign.lower()}%")
    if format:
        where.append("format = ?")
        params.append(format)
    lo, hi = _iso(launched_from, "launched_from"), _iso(launched_to, "launched_to")
    if lo:
        where.append("launched_on >= ?")
        params.append(lo)
    if hi:
        where.append("launched_on <= ?")
        params.append(hi)
    where_sql = ("WHERE " + " AND ".join(where)) if where else ""

    gcol = GROUPS[group_by]
    keys, group_sql, tiebreak = (AD_COLS, "ad_id", "ad_id") if gcol is None else (gcol, gcol, gcol)
    ratio_sql = ", ".join(f"{expr} AS {name}" for name, expr in RATIOS.items())
    sums_sql = ", ".join(f"{expr} AS {name}" for name, expr in SUMS.items())
    sql = f"""
        SELECT * FROM (
            SELECT {keys}, COUNT(*) AS n_ads, {sums_sql}, {ratio_sql}
            FROM ads {where_sql} GROUP BY {group_sql}
        ) ORDER BY ({order_by} IS NULL), {order_by} {direction.upper()}, {tiebreak} ASC LIMIT ?"""
    with db() as conn:
        rows = [dict(r) for r in conn.execute(sql, [*params, limit])]
        tot = dict(conn.execute(
            f"SELECT COUNT(*) AS n_ads, {sums_sql} FROM ads {where_sql}", params).fetchone())

    def clean(r: dict) -> dict:
        r["roas"] = None if r["roas"] is None else round(r["roas"], 3)
        r["ctr_pct"] = None if r.pop("ctr") is None else round(_ratio(r["clicks"], r["impressions"]) * 100, 3)
        r["cvr_pct"] = None if r.pop("cvr") is None else round(_ratio(r["purchases"], r["clicks"]) * 100, 3)
        r["cpa"] = None if r["cpa"] is None else round(r["cpa"], 1)
        r["cpc"] = None if r["cpc"] is None else round(r["cpc"], 2)
        return r

    rows = [clean(r) for r in rows]
    totals = {
        "n_ads": tot["n_ads"], **{k: (tot[k] or 0) for k in SUMS},
        "roas": None if not tot["spend"] else round(tot["revenue"] / tot["spend"], 3),
        "ctr_pct": None if not tot["impressions"] else round(100 * tot["clicks"] / tot["impressions"], 3),
        "cpa": None if not tot["purchases"] else round(tot["spend"] / tot["purchases"], 1),
    }
    return {
        "currency": "PKR",
        "filters": {k: v for k, v in dict(ad_ids=ad_ids, campaign=campaign, format=format, launched_from=lo,
                                          launched_to=hi, group_by=group_by, order_by=order_by,
                                          direction=direction, limit=limit).items() if v not in (None, "none")},
        "matched_ads": tot["n_ads"], "returned_rows": len(rows), "totals_for_all_matched_ads": totals, "rows": rows,
    }


def ads_overview() -> dict[str, Any]:
    with db() as conn:
        r = conn.execute("SELECT COUNT(*) n, MIN(launched_on) lo, MAX(launched_on) hi FROM ads").fetchone()
        camps = [x["campaign"] for x in conn.execute("SELECT DISTINCT campaign FROM ads ORDER BY campaign")]
    return {"n_ads": r["n"], "first_launch": r["lo"], "last_launch": r["hi"], "campaigns": camps}
