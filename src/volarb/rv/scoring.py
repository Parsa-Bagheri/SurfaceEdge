from __future__ import annotations

import numpy as np
import pandas as pd

from volarb.config import ScannerConfig


def score_candidates(df: pd.DataFrame, config: ScannerConfig) -> pd.DataFrame:
    scored = df.copy()
    finite_mask = (
        scored["fair_price"].notna()
        & np.isfinite(scored["fair_price"])
        & scored["market_price"].notna()
        & np.isfinite(scored["market_price"])
        & scored["fair_iv"].notna()
        & np.isfinite(scored["fair_iv"])
        & scored["market_iv"].notna()
        & np.isfinite(scored["market_iv"])
    )

    scored["candidate_flag"] = (
        scored["liquidity_pass"].fillna(False)
        & scored["residual_z"].abs().ge(config.min_abs_residual_z)
        & scored["net_edge"].ge(config.min_net_edge)
        & finite_mask
    )

    scored["signal_score"] = (
        scored["residual_z"].abs().fillna(0.0)
        * scored["net_edge"].clip(lower=0).fillna(0.0)
        * scored["liquidity_score"].clip(lower=0).fillna(0.0)
    )

    scored["confidence_bucket"] = np.where(
        scored["candidate_flag"]
        & scored["residual_z"].abs().ge(2.5)
        & scored["net_edge"].ge(0.03)
        & scored["proportional_spread"].le(0.05)
        & scored["open_interest"].ge(500),
        "HIGH",
        np.where(
            scored["candidate_flag"]
            & scored["residual_z"].abs().ge(2.0)
            & scored["net_edge"].ge(0.01)
            & scored["proportional_spread"].le(0.08)
            & scored["open_interest"].ge(100),
            "MEDIUM",
            np.where(scored["candidate_flag"], "LOW", "NONE"),
        ),
    )

    return scored.sort_values(
        ["candidate_flag", "signal_score"], ascending=[False, False]
    ).reset_index(drop=True)
