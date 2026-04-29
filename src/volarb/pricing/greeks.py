from __future__ import annotations

import math

import numpy as np
import pandas as pd

from volarb.config import ScannerConfig
from volarb.pricing.rates import dividend_yield_from_row

from .black_scholes import bs_d1_d2, bs_norm_cdf, bs_norm_pdf


def bs_delta(
    spot: float,
    strike: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    option_type: str,
) -> float:
    if spot <= 0 or strike <= 0 or T <= 0 or sigma <= 0:
        return float("nan")
    d1, _ = bs_d1_d2(spot, strike, T, r, q, sigma)
    discount = math.exp(-q * T)
    option = option_type.lower().strip()
    if option == "call":
        return discount * bs_norm_cdf(d1)
    if option == "put":
        return discount * (bs_norm_cdf(d1) - 1.0)
    return float("nan")


def bs_gamma(
    spot: float, strike: float, T: float, r: float, q: float, sigma: float
) -> float:
    if spot <= 0 or strike <= 0 or T <= 0 or sigma <= 0:
        return float("nan")
    d1, _ = bs_d1_d2(spot, strike, T, r, q, sigma)
    return math.exp(-q * T) * bs_norm_pdf(d1) / (spot * sigma * math.sqrt(T))


def bs_vega(
    spot: float, strike: float, T: float, r: float, q: float, sigma: float
) -> float:
    if spot <= 0 or strike <= 0 or T <= 0 or sigma <= 0:
        return float("nan")
    d1, _ = bs_d1_d2(spot, strike, T, r, q, sigma)
    return spot * math.exp(-q * T) * bs_norm_pdf(d1) * math.sqrt(T)


def add_greeks(
    df: pd.DataFrame, config: ScannerConfig, iv_column: str = "market_iv"
) -> pd.DataFrame:
    enriched = df.copy()
    if "T" not in enriched.columns:
        enriched["T"] = pd.to_numeric(enriched["dte"], errors="coerce") / 365.0

    def _compute(row: pd.Series) -> pd.Series:
        sigma = float(row.get(iv_column, np.nan))
        T = float(row.get("T", np.nan))
        spot = float(row.get("spot", np.nan))
        strike = float(row.get("strike", np.nan))
        option_type = str(row.get("option_type", ""))
        q = dividend_yield_from_row(row, config.dividend_yield)
        return pd.Series(
            {
                "delta": bs_delta(
                    spot,
                    strike,
                    T,
                    config.risk_free_rate,
                    q,
                    sigma,
                    option_type,
                ),
                "gamma": bs_gamma(spot, strike, T, config.risk_free_rate, q, sigma),
                "vega": bs_vega(spot, strike, T, config.risk_free_rate, q, sigma),
            }
        )

    greek_values = enriched.apply(_compute, axis=1)
    for column in ["delta", "gamma", "vega"]:
        enriched[column] = greek_values[column]
    return enriched
