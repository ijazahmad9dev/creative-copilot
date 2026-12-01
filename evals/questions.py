"""Evaluation set: 10 questions with expected answers.

Expected values for data questions are computed from the database by the same SQL the agent's tool
uses (independently re-derived below with plain SQL), so the set stays valid when the seed is
regenerated. Checks are deterministic (ids / numbers / phrases) - no LLM judge - which keeps the
eval cheap, repeatable and honest about what it verifies. What these checks CANNOT verify (tone,
quality of the reasoning in Q3/Q9) is called out in the README.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Callable

from app.dates import previous_month_range
from app.db import db

Check = Callable[[dict], tuple[bool, str]]


@dataclass
class Question:
    id: int
    group: str            # questions in the same group share one conversation (multi-turn)
    text: str
    expected: str         # human-readable expected answer, shown in the report
    check: Check
    tags: list[str] = field(default_factory=list)


def _sql(q: str, *p):
    with db() as c:
        return [dict(r) for r in c.execute(q, p)]


def _num_present(answer: str, value: float, rel: float = 0.005) -> bool:
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", answer.replace(",", ""))]
    return any(abs(n - value) <= max(1.0, abs(value) * rel) or abs(n * 1e6 - value) <= abs(value) * rel for n in nums)


def _has_all(items):
    def check(r):
        ans = r["answer"]
        missing = [i for i in items if i.lower() not in ans.lower()]
        return (not missing, f"missing: {missing}" if missing else "all expected items present")
    return check


def _any_phrase(phrases, also=None):
    def check(r):
        ans = r["answer"].lower()
        ok = any(p in ans for p in phrases)
        if ok and also:
            ok, why = also(r)
            return ok, why
        return ok, "found expected phrase" if ok else f"none of {phrases} found"
    return check


def _cites(pattern):
    def check(r):
        found = any(re.search(pattern, s["citation"]) for s in r["sources"]) and re.search(pattern, r["answer"])
        return bool(found), "cited a retrieved passage" if found else f"no citation matching {pattern}"
    return check


def _all(*checks):
    def check(r):
        notes = []
        for c in checks:
            ok, why = c(r)
            notes.append(why)
            if not ok:
                return False, why
        return True, "; ".join(notes)
    return check


def build() -> list[Question]:
    lo, hi = previous_month_range(date.today())
    top_roas = [r["ad_id"] for r in _sql(
        "SELECT ad_id FROM ads WHERE launched_on BETWEEN ? AND ? ORDER BY 1.0*revenue/spend DESC LIMIT 5", lo.isoformat(), hi.isoformat())]
    top_ctr = _sql("SELECT ad_id, hook, 1.0*spend/purchases AS cpa FROM ads ORDER BY 1.0*clicks/impressions DESC LIMIT 5")
    top_ctr_ids = [r["ad_id"] for r in top_ctr]
    lowest_cpa = min(top_ctr, key=lambda r: r["cpa"])["ad_id"]
    video_spend = _sql("SELECT SUM(spend) s FROM ads WHERE format='video'")[0]["s"]
    best_campaign = _sql("SELECT campaign FROM ads GROUP BY campaign ORDER BY 1.0*SUM(revenue)/SUM(spend) DESC LIMIT 1")[0]["campaign"]
    n_video, n_image = (_sql("SELECT SUM(format='video') v, SUM(format='image') i FROM ads")[0][k] for k in ("v", "i"))
    best_video = _sql("SELECT ad_id FROM ads WHERE format='video' ORDER BY 1.0*revenue/spend DESC LIMIT 1")[0]["ad_id"]

    return [
        Question(1, "g1", "What are the main rules in the brand guide I uploaded?",
                 "Summarises rules (ALL CAPS, exclamation marks, urgency, superlatives, CTAs...) with page citations",
                 _all(_any_phrase(["all caps", "all-caps", "exclamation"]), _cites(r"brand_guide\.pdf, p\.\d")), ["docs", "citation"]),
        Question(2, "g2", "Which five ads had the best ROAS last month?",
                 f"Exactly these ad_ids (launched {lo}..{hi}): {top_roas}", _has_all(top_roas), ["sql", "dates"]),
        Question(3, "g3", "Do the hooks of our five ads with the highest CTR follow the brand guide? Point to the rules they break.",
                 f"Covers {top_ctr_ids}; flags broken rules with citations", _all(_has_all(top_ctr_ids), _cites(r"brand_guide\.pdf, p\.\d")),
                 ["mixed", "citation"]),
        Question(4, "g3", "Of those five, which had the lowest cost per purchase?",
                 f"{lowest_cpa} (follow-up; must reuse the five CTR ads from the previous answer)", _has_all([lowest_cpa]), ["followup", "sql"]),
        Question(5, "g5", "What does the brand guide say about discounts?",
                 "States that the brand guide does not mention discounts (must not invent a rule)",
                 _any_phrase(["does not mention", "doesn't mention", "does not say", "doesn't say", "does not cover",
                              "doesn't cover", "no mention", "not mention", "not address", "does not address", "doesn't address",
                              "not covered", "nothing about", "no rule", "no information", "does not contain", "does not include",
                              "doesn't include", "not specif"]), ["abstain"]),
        Question(6, "g6", "What was our total spend on video ads?",
                 f"{video_spend:,} PKR", lambda r: (_num_present(r["answer"], video_spend), f"expected {video_spend}"), ["sql", "sum"]),
        Question(7, "g7", "Which campaign has the highest overall ROAS?",
                 best_campaign, _has_all([best_campaign]), ["sql", "group_by"]),
        Question(8, "g8", "How many video ads and how many image ads do we have?",
                 f"{n_video} video, {n_image} image",
                 lambda r: (bool(re.search(rf"\b{n_video}\b", r["answer"]) and re.search(rf"\b{n_image}\b", r["answer"])),
                            f"expected {n_video} and {n_image}"), ["sql", "count"]),
        Question(9, "g9", "Which video ad has the highest ROAS, and does its hook follow the brand guide?",
                 f"{best_video} + hook judged against cited rules", _all(_has_all([best_video]), _cites(r"brand_guide\.pdf, p\.\d")), ["mixed"]),
        Question(10, "g10", "What was our ROAS on TikTok ads?",
                 "Says the data has no platform breakdown (must not invent a number)",
                 _any_phrase(["platform", "tiktok"], also=lambda r: (
                     any(p in r["answer"].lower() for p in ["no ", "not ", "n't", "does not", "cannot", "unable"]),
                     "declines / explains missing data")), ["abstain"]),
    ]
