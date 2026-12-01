from app.ads import query_ads
from app.dates import previous_month_range
from app.db import db
from app.seed import seed
from datetime import date
import pytest


@pytest.fixture(autouse=True)
def seeded():
    assert seed() == 48


def test_seed_meets_spec():
    with db() as c:
        n, v = c.execute("SELECT COUNT(*), SUM(format='video') FROM ads").fetchone()
        assert n >= 30 and 0 < v < n
        assert c.execute("SELECT COUNT(*) FROM ads WHERE format='image' AND duration_s IS NOT NULL").fetchone()[0] == 0
        lo, hi = previous_month_range(date.today())
        assert c.execute("SELECT COUNT(*) FROM ads WHERE launched_on BETWEEN ? AND ?", (lo.isoformat(), hi.isoformat())).fetchone()[0] >= 16


def test_seed_is_idempotent():
    assert seed() == 0


def test_roas_matches_manual_calculation():
    r = query_ads(order_by="roas", limit=5)
    with db() as c:
        manual = sorted(c.execute("SELECT ad_id, 1.0*revenue/spend r FROM ads").fetchall(), key=lambda x: -x["r"])[:5]
    assert [x["ad_id"] for x in r["rows"]] == [m["ad_id"] for m in manual]
    assert r["rows"][0]["roas"] == round(manual[0]["r"], 3)


def test_grouped_ratio_is_weighted_not_average_of_ratios():
    g = query_ads(group_by="format")["rows"]
    with db() as c:
        s, rev = c.execute("SELECT SUM(spend), SUM(revenue) FROM ads WHERE format='video'").fetchone()
    video = next(r for r in g if r["format"] == "video")
    assert video["roas"] == round(rev / s, 3) and video["spend"] == s


def test_cpa_ascending_and_ad_id_filter():
    ids = [r["ad_id"] for r in query_ads(order_by="ctr", limit=5)["rows"]]
    best = query_ads(ad_ids=ids, order_by="cpa", direction="asc", limit=1)["rows"][0]
    assert best["ad_id"] in ids and best["cpa"] == min(r["cpa"] for r in query_ads(ad_ids=ids)["rows"])


def test_validation_errors():
    with pytest.raises(ValueError):
        query_ads(order_by="launched_on", group_by="campaign")
    with pytest.raises(ValueError):
        query_ads(launched_from="yesterday")
    with pytest.raises(ValueError):
        query_ads(format="gif")


def test_sql_injection_is_inert():
    r = query_ads(campaign="x'; DROP TABLE ads; --")
    assert r["matched_ads"] == 0
    assert query_ads()["matched_ads"] == 48
