from __future__ import annotations

from math import erf, exp, log, pi, sqrt


def _norm_cdf(value: float) -> float:
    return 0.5 * (1.0 + erf(value / sqrt(2.0)))


def _norm_pdf(value: float) -> float:
    return exp(-0.5 * value * value) / sqrt(2.0 * pi)


def _validate_option_type(option_type: str) -> str:
    normalized = option_type.lower().strip()
    if normalized not in {"call", "put"}:
        raise ValueError(f"Invalid option_type: {option_type}")
    return normalized


def _d1_d2(
    spot: float, strike: float, T: float, r: float, q: float, sigma: float
) -> tuple[float, float]:
    variance_term = sigma * sqrt(T)
    d1 = (log(spot / strike) + (r - q + 0.5 * sigma * sigma) * T) / variance_term
    d2 = d1 - variance_term
    return d1, d2


def bs_price(
    spot: float,
    strike: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    option_type: str,
) -> float:
    option = _validate_option_type(option_type)
    if spot <= 0 or strike <= 0:
        return float("nan")
    if T <= 0:
        intrinsic = (
            max(spot - strike, 0.0) if option == "call" else max(strike - spot, 0.0)
        )
        return float(intrinsic)

    discounted_spot = spot * exp(-q * T)
    discounted_strike = strike * exp(-r * T)
    if sigma <= 0:
        forward_intrinsic = (
            max(discounted_spot - discounted_strike, 0.0)
            if option == "call"
            else max(discounted_strike - discounted_spot, 0.0)
        )
        return float(forward_intrinsic)

    d1, d2 = _d1_d2(spot, strike, T, r, q, sigma)
    if option == "call":
        return float(
            discounted_spot * _norm_cdf(d1) - discounted_strike * _norm_cdf(d2)
        )
    return float(discounted_strike * _norm_cdf(-d2) - discounted_spot * _norm_cdf(-d1))


def bs_norm_pdf(value: float) -> float:
    return _norm_pdf(value)


def bs_norm_cdf(value: float) -> float:
    return _norm_cdf(value)


def bs_d1_d2(
    spot: float, strike: float, T: float, r: float, q: float, sigma: float
) -> tuple[float, float]:
    return _d1_d2(spot, strike, T, r, q, sigma)
