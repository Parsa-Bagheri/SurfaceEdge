from __future__ import annotations

from collections.abc import Mapping

import numpy as np


def forward_price(spot, T, r: float, q: float):
    return np.asarray(spot, dtype=float) * np.exp((r - q) * np.asarray(T, dtype=float))


def dividend_yield_from_forward(spot, T, r: float, forward, fallback_q: float):
    spot_values = np.asarray(spot, dtype=float)
    t_values = np.asarray(T, dtype=float)
    forward_values = np.asarray(forward, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        implied_q = r - np.log(forward_values / spot_values) / t_values
    return np.where(
        np.isfinite(implied_q)
        & np.isfinite(spot_values)
        & np.isfinite(forward_values)
        & np.isfinite(t_values)
        & (spot_values > 0)
        & (forward_values > 0)
        & (t_values > 0),
        implied_q,
        fallback_q,
    )


def dividend_yield_from_row(row: Mapping[str, object], fallback_q: float) -> float:
    try:
        value = float(row.get("pricing_dividend_yield", fallback_q))
    except (TypeError, ValueError):
        return fallback_q
    return value if np.isfinite(value) else fallback_q
