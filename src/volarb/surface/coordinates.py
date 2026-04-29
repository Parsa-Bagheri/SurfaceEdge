from __future__ import annotations

import numpy as np
import pandas as pd

from volarb.config import ScannerConfig
from volarb.pricing.rates import dividend_yield_from_forward, forward_price


def add_surface_coordinates(df: pd.DataFrame, config: ScannerConfig) -> pd.DataFrame:
    enriched = df.copy()
    enriched["T"] = pd.to_numeric(enriched["dte"], errors="coerce") / 365.0
    fallback_forward = forward_price(
        enriched["spot"], enriched["T"], config.risk_free_rate, config.dividend_yield
    )
    if "pricing_forward" in enriched.columns:
        enriched["forward"] = np.where(
            enriched["pricing_forward"].notna()
            & np.isfinite(enriched["pricing_forward"])
            & (enriched["pricing_forward"] > 0),
            enriched["pricing_forward"],
            fallback_forward,
        )
    else:
        enriched["forward"] = fallback_forward
    if "pricing_dividend_yield" not in enriched.columns:
        enriched["pricing_dividend_yield"] = dividend_yield_from_forward(
            enriched["spot"],
            enriched["T"],
            config.risk_free_rate,
            enriched["forward"],
            config.dividend_yield,
        )
    enriched["moneyness"] = np.where(
        enriched["spot"] > 0, enriched["strike"] / enriched["spot"], np.nan
    )
    enriched["log_moneyness"] = np.where(
        (enriched["strike"] > 0) & (enriched["forward"] > 0),
        np.log(enriched["strike"] / enriched["forward"]),
        np.nan,
    )
    enriched["total_variance"] = np.where(
        np.isfinite(enriched["market_iv"]) & (enriched["T"] > 0),
        np.square(enriched["market_iv"]) * enriched["T"],
        np.nan,
    )

    coord_valid = (
        enriched["T"].notna()
        & np.isfinite(enriched["T"])
        & (enriched["T"] > 0)
        & enriched["forward"].notna()
        & np.isfinite(enriched["forward"])
        & (enriched["forward"] > 0)
        & enriched["log_moneyness"].notna()
        & np.isfinite(enriched["log_moneyness"])
    )
    if "surface_eligible" in enriched.columns:
        if config.use_total_variance_fit:
            coord_valid = (
                coord_valid
                & enriched["total_variance"].notna()
                & np.isfinite(enriched["total_variance"])
            )
        enriched["surface_eligible"] = enriched["surface_eligible"] & coord_valid
    return enriched
