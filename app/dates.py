from __future__ import annotations

from datetime import date, timedelta


def previous_month_range(today: date) -> tuple[date, date]:
    """First and last day of the calendar month before `today`."""
    last_prev = today.replace(day=1) - timedelta(days=1)
    return last_prev.replace(day=1), last_prev
