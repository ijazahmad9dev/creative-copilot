"""List prices in USD per 1M tokens (input, output).

These are *notional* costs: on a free tier the real bill is $0, but we still record what the
call would cost at list price so cost per turn / per upload is visible. Update the table if
prices change. Unknown models are recorded with cost 0 and flagged in the span metadata.
"""
from __future__ import annotations

PRICES: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-embedding-001": (0.15, 0.0),
}


def price_for(model: str | None) -> tuple[float, float] | None:
    if not model:
        return None
    name = model.removeprefix("models/")
    best = None
    for key in PRICES:  # longest matching prefix wins
        if name.startswith(key) and (best is None or len(key) > len(best)):
            best = key
    return PRICES[best] if best else None


def cost_usd(model: str | None, input_tokens: int, output_tokens: int) -> tuple[float, bool]:
    """Returns (cost, known_model)."""
    p = price_for(model)
    if p is None:
        return 0.0, False
    return (input_tokens * p[0] + output_tokens * p[1]) / 1_000_000, True
