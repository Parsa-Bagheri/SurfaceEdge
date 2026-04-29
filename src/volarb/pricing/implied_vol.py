from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq

from .black_scholes import bs_price


def _price_bounds(
    spot: float, strike: float, T: float, r: float, q: float, option_type: str
) -> tuple[float, float]:
    discounted_spot = spot * math.exp(-q * T)
    discounted_strike = strike * math.exp(-r * T)
    if option_type == "call":
        lower = max(discounted_spot - discounted_strike, 0.0)
        upper = discounted_spot
    else:
        lower = max(discounted_strike - discounted_spot, 0.0)
        upper = discounted_strike
    return lower, upper


def implied_vol(
    price: float,
    spot: float,
    strike: float,
    T: float,
    r: float,
    q: float,
    option_type: str,
) -> float:
    try:
        normalized_option_type = option_type.lower().strip()
    except AttributeError:
        return float("nan")

    if normalized_option_type not in {"call", "put"}:
        return float("nan")
    if not all(math.isfinite(value) for value in [price, spot, strike, T, r, q]):
        return float("nan")
    if price <= 0 or spot <= 0 or strike <= 0 or T <= 0:
        return float("nan")

    lower, upper = _price_bounds(spot, strike, T, r, q, normalized_option_type)
    tolerance = 1e-8
    if price < lower - tolerance or price > upper + tolerance:
        return float("nan")

    low = 1e-6
    high = 5.0
    f_low = bs_price(spot, strike, T, r, q, low, normalized_option_type) - price
    f_high = bs_price(spot, strike, T, r, q, high, normalized_option_type) - price
    if abs(f_low) < tolerance:
        return low
    if abs(f_high) < tolerance:
        return high
    if np.sign(f_low) == np.sign(f_high):
        return float("nan")

    try:
        return float(
            brentq(
                lambda sigma: (
                    bs_price(spot, strike, T, r, q, sigma, normalized_option_type)
                    - price
                ),
                low,
                high,
                maxiter=200,
            )
        )
    except (ValueError, RuntimeError, OverflowError):
        return float("nan")
