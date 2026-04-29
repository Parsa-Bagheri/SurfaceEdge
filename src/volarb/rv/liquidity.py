from __future__ import annotations

import numpy as np
import pandas as pd

from volarb.config import ScannerConfig


def _join_reasons(
    df: pd.DataFrame, conditions: list[tuple[str, pd.Series]]
) -> pd.Series:
    values: list[str] = []
    for idx in df.index:
        row_reasons = [
            reason for reason, series in conditions if not bool(series.loc[idx])
        ]
        values.append(";".join(row_reasons))
    return pd.Series(values, index=df.index, dtype="object")


def apply_liquidity_filters(df: pd.DataFrame, config: ScannerConfig) -> pd.DataFrame:
    filtered = df.copy()

    delta_ok = pd.Series(True, index=filtered.index)
    if "delta" in filtered.columns:
        delta_ok = filtered["delta"].abs().between(0.03, 0.97)

    vega_ok = pd.Series(True, index=filtered.index)
    if "vega" in filtered.columns:
        vega_ok = filtered["vega"].fillna(-np.inf) >= config.min_vega

    otm_signal_ok = pd.Series(True, index=filtered.index)
    if config.use_otm_only_for_candidates and "forward" in filtered.columns:
        otm_signal_ok = (
            filtered["option_type"].eq("call")
            & filtered["strike"].ge(filtered["forward"])
        ) | (
            filtered["option_type"].eq("put")
            & filtered["strike"].le(filtered["forward"])
        )

    conditions = [
        (
            "invalid_bid_ask",
            filtered["bid"].notna()
            & filtered["ask"].notna()
            & (filtered["bid"] > 0)
            & (filtered["ask"] > filtered["bid"]),
        ),
        (
            "invalid_mid",
            filtered["mid"].notna()
            & np.isfinite(filtered["mid"])
            & (filtered["mid"] > 0),
        ),
        (
            "spread_too_wide",
            filtered["proportional_spread"].notna()
            & np.isfinite(filtered["proportional_spread"])
            & (filtered["proportional_spread"] <= config.max_proportional_spread),
        ),
        (
            "low_open_interest",
            filtered["open_interest"].fillna(0) >= config.min_open_interest,
        ),
        ("low_volume", filtered["volume"].fillna(0) >= config.min_volume),
        (
            "dte_out_of_range",
            filtered["dte"].between(config.dte_min, config.dte_max, inclusive="both"),
        ),
        (
            "moneyness_out_of_range",
            filtered["moneyness"].notna()
            & filtered["moneyness"].between(
                config.moneyness_min, config.moneyness_max, inclusive="both"
            ),
        ),
        (
            "market_iv_out_of_range",
            filtered["market_iv"].notna()
            & np.isfinite(filtered["market_iv"])
            & filtered["market_iv"].between(config.min_iv, config.max_iv),
        ),
        (
            "fair_iv_missing",
            filtered["fair_iv"].notna() & np.isfinite(filtered["fair_iv"]),
        ),
        ("delta_extreme", delta_ok),
        ("vega_too_small", vega_ok),
        ("not_otm_candidate", otm_signal_ok),
    ]

    liquidity_pass = pd.Series(True, index=filtered.index)
    for _, condition in conditions:
        liquidity_pass &= condition.fillna(False)
    filtered["liquidity_pass"] = liquidity_pass

    spread_component = np.maximum(
        0.0,
        1.0
        - filtered["proportional_spread"].fillna(np.inf)
        / max(config.max_proportional_spread, 1e-8),
    )
    oi_component = np.minimum(
        1.0,
        np.log1p(filtered["open_interest"].fillna(0).clip(lower=0)) / np.log1p(5000),
    )
    volume_component = np.minimum(
        1.0, np.log1p(filtered["volume"].fillna(0).clip(lower=0)) / np.log1p(1000)
    )
    filtered["liquidity_score"] = (
        0.5 * spread_component + 0.3 * oi_component + 0.2 * volume_component
    ).clip(0.0, 1.0)
    filtered["liquidity_rejection_reasons"] = _join_reasons(filtered, conditions)
    return filtered
