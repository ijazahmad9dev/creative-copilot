"""Synthetic ad data generator. Deterministic (fixed RNG seed); dates are anchored to `today`.

    python -m app.seed            # seed if the table is empty
    python -m app.seed --reset    # wipe and regenerate (e.g. to re-anchor dates to today)

Design notes
* 48 ads, 5 campaigns, ~50% video. At least 16 ads launch in the previous calendar month so
  "last month" questions always have enough rows to rank.
* ~35% of hooks/CTAs deliberately break the sample brand guide (ALL CAPS, "!", urgency,
  superlatives, emojis, health claims, unapproved CTAs). Those ads get a CTR bump, which is
  realistic (clickbait often has a higher CTR but a worse conversion rate) and makes the
  "do the top-CTR hooks follow the brand guide?" question interesting.
"""
from __future__ import annotations

import argparse
import random
from datetime import date, timedelta

from .dates import previous_month_range
from .db import db, init_db

CAMPAIGNS = ["Summer Sale 2026", "Autumn Basics 2026", "Black Friday 2026", "Wedding Season 2026", "Everyday Essentials"]
STYLES = ["customer testimonial", "founder story", "unboxing", "behind the scenes", "lookbook", "how-to",
          "UGC reaction", "product close-up", "comparison", "festive greeting"]
GOOD_HOOKS = [
    "I almost returned it, then I wore it twice", "Here is what changed after one week",
    "Our customers keep coming back for this", "You asked, so we made it softer",
    "Three minutes to a calmer morning", "Meet the kurta that survives every wash",
    "A small change that fits your day", "See how Ayesha styles it for work",
    "Made in Lahore, designed for your routine", "Why we rebuilt this from scratch",
    "Wondering if it fits? Watch this", "Pack for the weekend in one bag",
    "This is how we choose our fabric", "Your first day back, sorted", "Notice the stitching on the cuff",
    "We tested it for six months", "A gift she will actually use", "Soft on skin, simple to wash",
    "Ready for Eid in four steps", "What our tailor wants you to know",
]
BAD_HOOKS = [
    "BUY NOW before it's gone!!!", "Last chance - only 24 hours left", "The BEST lawn collection in Pakistan",
    "Guaranteed to fix your skin in 7 days", "Hurry! Everyone is grabbing this \U0001F525",
    "Why other brands can't compete with us", "You won't believe what happened next!",
    "World's softest fabric, period", "Cures back pain while you sleep", "Stop wasting money on cheap brands",
    "Only 5 left in stock - order today", "This number one rated set is flying off shelves",
    "OMG you need to see this right now",
    "I almost returned it, then I realised it was totally worth every single rupee we spent",
]
GOOD_CTAS = ["Shop now", "Learn more", "See the collection", "Get started"]
BAD_CTAS = ["Buy NOW!!", "Grab yours", "Order today", "Don't miss out"]


def build_rows(today: date | None = None) -> list[dict]:
    today = today or date.today()
    rng = random.Random(42)
    lo, hi = previous_month_range(today)
    span = (hi - lo).days
    n_total, n_prev = 48, 16
    dates = [lo + timedelta(days=rng.randint(0, span)) for _ in range(n_prev)]
    dates += [today - timedelta(days=rng.randint(1, 110)) for _ in range(n_total - n_prev)]
    dates.sort()

    rows = []
    for i, d in enumerate(dates, start=1):
        bad = rng.random() < 0.35
        hook = rng.choice(BAD_HOOKS if bad else GOOD_HOOKS)
        cta = rng.choice(BAD_CTAS if (bad and rng.random() < 0.6) else GOOD_CTAS)
        is_video = rng.random() < 0.5
        campaign = rng.choice(CAMPAIGNS)
        impressions = int(min(1_500_000, max(60_000, rng.lognormvariate(12.5, 0.6))))
        ctr = rng.uniform(0.008, 0.028) + (0.006 if bad else 0) + (0.002 if is_video else 0)
        clicks = int(impressions * ctr)
        cvr = rng.uniform(0.008, 0.045) * (0.8 if bad else 1.0)
        purchases = max(1, int(clicks * cvr))
        revenue = int(purchases * rng.uniform(2200, 4200) * rng.uniform(0.9, 1.1))
        spend = max(500, int(impressions / 1000 * rng.uniform(450, 1400) / 500) * 500)  # CPM in PKR
        rows.append(dict(
            ad_id=f"AD-{i:04d}", ad_name=f"{campaign.split(' 20')[0]}, {rng.choice(STYLES)}", campaign=campaign,
            format="video" if is_video else "image", duration_s=rng.randint(12, 58) if is_video else None,
            hook=hook, cta=cta, launched_on=d.isoformat(), spend=spend, impressions=impressions, clicks=clicks,
            purchases=purchases, revenue=revenue))
    return rows


def seed(reset: bool = False, today: date | None = None) -> int:
    init_db()
    with db() as conn:
        if reset:
            conn.execute("DELETE FROM ads")
        if conn.execute("SELECT COUNT(*) FROM ads").fetchone()[0]:
            return 0
        rows = build_rows(today)
        cols = list(rows[0])
        conn.executemany(f"INSERT INTO ads ({','.join(cols)}) VALUES ({','.join(':' + c for c in cols)})", rows)
        return len(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true")
    n = seed(reset=ap.parse_args().reset)
    print(f"seeded {n} ads" if n else "ads table already populated (use --reset to regenerate)")
