from __future__ import annotations

import numpy as np
import pandas as pd

from volarb.config import ScannerConfig
from volarb.pricing.black_scholes import bs_price
from volarb.pricing.rates import dividend_yield_from_row
from volarb.surface.fitter import FairVolSurface


MIN_ZSCORE_SCALE = 1e-8


def _robust_zscore(series: pd.Series) -> pd.Series:
    clean = series.replace([np.inf, -np.inf], np.nan).dropna()
    if clean.empty:
        return pd.Series(np.nan, index=series.index)

    median = float(clean.median())
    mad = float((clean - median).abs().median())
    robust_std = 1.4826 * mad if np.isfinite(mad) and mad > MIN_ZSCORE_SCALE else np.nan
    if not np.isfinite(robust_std):
        std = float(clean.std(ddof=0))
        if not np.isfinite(std) or std <= MIN_ZSCORE_SCALE:
            return pd.Series(np.nan, index=series.index)
        robust_std = std
    return (series - median) / robust_std


def compute_residuals(
    df: pd.DataFrame, surface: FairVolSurface, config: ScannerConfig
) -> pd.DataFrame:
    enriched = df.copy()
    enriched["fair_iv"] = surface.predict_iv(
        enriched["log_moneyness"].to_numpy(), enriched["T"].to_numpy()
    )
    enriched["market_price"] = enriched["mid"]

    def _fair_price(row: pd.Series) -> float:
        if not np.isfinite(row.get("fair_iv", np.nan)):
            return np.nan
        return bs_price(
            spot=float(row["spot"]),
            strike=float(row["strike"]),
            T=float(row["T"]),
            r=config.risk_free_rate,
            q=dividend_yield_from_row(row, config.dividend_yield),
            sigma=float(row["fair_iv"]),
            option_type=str(row["option_type"]),
        )

    enriched["fair_price"] = enriched.apply(_fair_price, axis=1)
    enriched["iv_residual"] = enriched["market_iv"] - enriched["fair_iv"]
    enriched["abs_iv_residual"] = enriched["iv_residual"].abs()
    enriched["dollar_edge"] = enriched["market_price"] - enriched["fair_price"]
    enriched["abs_dollar_edge"] = enriched["dollar_edge"].abs()
    enriched["net_edge"] = enriched["abs_dollar_edge"] - enriched["half_spread"]
    enriched["richness_direction"] = np.where(
        enriched["dollar_edge"] > 0,
        "rich",
        np.where(enriched["dollar_edge"] < 0, "cheap", "fair"),
    )
    enriched["residual_z"] = enriched.groupby("expiration", group_keys=False)[
        "iv_residual"
    ].transform(_robust_zscore)
    return enriched
