from __future__ import annotations

import math

import numpy as np
import pandas as pd

from volarb.config import ScannerConfig
from volarb.pricing.implied_vol import implied_vol
from volarb.pricing.rates import (
    dividend_yield_from_forward,
    dividend_yield_from_row,
    forward_price,
)


def _recompute_market_iv(row: pd.Series, config: ScannerConfig) -> float:
    if not math.isfinite(float(row.get("mid", np.nan))):
        return np.nan
    if float(row.get("mid", 0.0)) <= 0:
        return np.nan
    return implied_vol(
        price=float(row["mid"]),
        spot=float(row["spot"]),
        strike=float(row["strike"]),
        T=float(row["dte"]) / 365.0,
        r=config.risk_free_rate,
        q=dividend_yield_from_row(row, config.dividend_yield),
        option_type=str(row["option_type"]),
    )


def _expiry_parity_forwards(
    df: pd.DataFrame, config: ScannerConfig, valid_pair_quote: pd.Series
) -> dict[pd.Timestamp, float]:
    quote_rows = df[
        valid_pair_quote
        & df["expiration"].notna()
        & df["strike"].notna()
        & df["spot"].notna()
        & df["dte"].notna()
        & (df["strike"] > 0)
        & (df["spot"] > 0)
        & (df["dte"] > 0)
    ].copy()
    if quote_rows.empty:
        return {}

    pair_columns = ["expiration", "strike", "dte", "spot", "mid", "fallback_forward"]
    calls = quote_rows[quote_rows["option_type"].eq("call")][pair_columns]
    puts = quote_rows[quote_rows["option_type"].eq("put")][pair_columns]
    pairs = calls.merge(
        puts,
        on=["expiration", "strike"],
        suffixes=("_call", "_put"),
        how="inner",
    )
    if pairs.empty:
        return {}

    pairs["T"] = pairs["dte_call"] / 365.0
    pairs["parity_forward"] = pairs["strike"] + np.exp(
        config.risk_free_rate * pairs["T"]
    ) * (pairs["mid_call"] - pairs["mid_put"])
    pairs["spot_ref"] = (pairs["spot_call"] + pairs["spot_put"]) / 2.0
    pairs["fallback_forward_ref"] = (
        pairs["fallback_forward_call"] + pairs["fallback_forward_put"]
    ) / 2.0
    pairs["abs_log_moneyness"] = np.abs(
        np.log(pairs["strike"] / pairs["fallback_forward_ref"])
    )
    pairs = pairs[
        np.isfinite(pairs["parity_forward"])
        & np.isfinite(pairs["spot_ref"])
        & (pairs["parity_forward"] > pairs["spot_ref"] * 0.5)
        & (pairs["parity_forward"] < pairs["spot_ref"] * 1.5)
    ].copy()
    if pairs.empty:
        return {}

    expiry_forwards: dict[pd.Timestamp, float] = {}
    for expiration, group in pairs.groupby("expiration"):
        nearest = group.sort_values("abs_log_moneyness").head(10)
        if not nearest.empty:
            expiry_forwards[pd.Timestamp(expiration)] = float(
                nearest["parity_forward"].median()
            )
    return expiry_forwards


def _add_pricing_forwards(
    cleaned: pd.DataFrame,
    config: ScannerConfig,
    valid_bid_ask: pd.Series,
    valid_mid: pd.Series,
) -> pd.DataFrame:
    enriched = cleaned.copy()
    t_values = pd.to_numeric(enriched["dte"], errors="coerce") / 365.0
    enriched["fallback_forward"] = forward_price(
        enriched["spot"], t_values, config.risk_free_rate, config.dividend_yield
    )
    valid_pair_quote = (
        valid_bid_ask
        & valid_mid
        & enriched["proportional_spread"].notna()
        & np.isfinite(enriched["proportional_spread"])
        & (
            enriched["proportional_spread"]
            <= max(config.max_proportional_spread * 1.5, 0.25)
        )
    )
    expiry_forwards = _expiry_parity_forwards(enriched, config, valid_pair_quote)
    enriched["parity_forward"] = enriched["expiration"].map(expiry_forwards)
    has_parity_forward = (
        enriched["parity_forward"].notna()
        & np.isfinite(enriched["parity_forward"])
        & (enriched["parity_forward"] > 0)
    )
    enriched["pricing_forward"] = np.where(
        has_parity_forward, enriched["parity_forward"], enriched["fallback_forward"]
    )
    enriched["forward_source"] = np.where(
        has_parity_forward, "put_call_parity", "spot_carry"
    )
    enriched["pricing_dividend_yield"] = dividend_yield_from_forward(
        enriched["spot"],
        t_values,
        config.risk_free_rate,
        enriched["pricing_forward"],
        config.dividend_yield,
    )
    return enriched


def _join_reasons(df: pd.DataFrame, flags: list[tuple[str, str]]) -> pd.Series:
    values: list[str] = []
    for _, row in df.iterrows():
        reasons = [reason for flag_name, reason in flags if not bool(row[flag_name])]
        values.append(";".join(reasons))
    return pd.Series(values, index=df.index, dtype="object")


def clean_option_chain(df: pd.DataFrame, config: ScannerConfig) -> pd.DataFrame:
    cleaned = df.copy()
    for column in [
        "strike",
        "bid",
        "ask",
        "last",
        "volume",
        "open_interest",
        "market_iv",
        "spot",
        "dte",
    ]:
        if column in cleaned.columns:
            cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    cleaned["option_type"] = cleaned["option_type"].astype(str).str.lower()
    cleaned["expiration"] = pd.to_datetime(
        cleaned["expiration"], errors="coerce"
    ).dt.tz_localize(None)
    cleaned["quote_date"] = pd.to_datetime(
        cleaned["quote_date"], errors="coerce"
    ).dt.tz_localize(None)

    missing_dte = (
        cleaned["dte"].isna()
        & cleaned["expiration"].notna()
        & cleaned["quote_date"].notna()
    )
    cleaned.loc[missing_dte, "dte"] = (
        cleaned.loc[missing_dte, "expiration"].dt.normalize()
        - cleaned.loc[missing_dte, "quote_date"].dt.normalize()
    ).dt.days

    cleaned["mid"] = (cleaned["bid"] + cleaned["ask"]) / 2.0
    cleaned["spread"] = cleaned["ask"] - cleaned["bid"]
    cleaned["half_spread"] = cleaned["spread"] / 2.0
    cleaned["proportional_spread"] = np.where(
        cleaned["mid"] > 0, cleaned["spread"] / cleaned["mid"], np.nan
    )
    cleaned["vendor_market_iv"] = cleaned["market_iv"]
    cleaned["market_iv_source"] = np.where(
        cleaned["market_iv"].notna(), "vendor", "missing"
    )

    valid_bid_ask = (
        cleaned["bid"].notna()
        & cleaned["ask"].notna()
        & (cleaned["bid"] > 0)
        & (cleaned["ask"] > cleaned["bid"])
    )
    valid_mid = (
        cleaned["mid"].notna() & np.isfinite(cleaned["mid"]) & (cleaned["mid"] > 0)
    )
    cleaned = _add_pricing_forwards(cleaned, config, valid_bid_ask, valid_mid)
    recompute_mask = valid_bid_ask & valid_mid

    if recompute_mask.any():
        recomputed = cleaned.loc[recompute_mask].apply(
            lambda row: _recompute_market_iv(row, config), axis=1
        )
        finite_recomputed = recomputed.notna() & np.isfinite(recomputed)
        cleaned.loc[recompute_mask, "market_iv"] = np.nan
        cleaned.loc[recompute_mask, "market_iv_source"] = "mid_recompute_failed"
        cleaned.loc[recomputed.index[finite_recomputed], "market_iv"] = recomputed.loc[
            finite_recomputed
        ]
        cleaned.loc[recomputed.index[finite_recomputed], "market_iv_source"] = (
            "mid_recomputed"
        )

    cleaned["moneyness"] = np.where(
        cleaned["spot"] > 0, cleaned["strike"] / cleaned["spot"], np.nan
    )

    cleaned["valid_bid_ask"] = valid_bid_ask
    cleaned["valid_mid"] = valid_mid
    cleaned["valid_iv"] = (
        cleaned["market_iv"].notna()
        & np.isfinite(cleaned["market_iv"])
        & cleaned["market_iv"].between(config.min_iv, config.max_iv)
    )
    cleaned["valid_dte"] = (
        cleaned["dte"].notna()
        & np.isfinite(cleaned["dte"])
        & (cleaned["dte"] >= 1)
        & (cleaned["dte"] <= max(config.dte_max * 2, 365))
    )
    cleaned["valid_oi"] = cleaned["open_interest"].fillna(0) > 0
    cleaned["valid_volume"] = cleaned["volume"].fillna(0) >= 0
    cleaned["valid_spread"] = (
        cleaned["proportional_spread"].notna()
        & np.isfinite(cleaned["proportional_spread"])
        & (
            cleaned["proportional_spread"]
            <= max(config.max_proportional_spread * 1.5, 0.25)
        )
    )
    cleaned["valid_moneyness"] = cleaned["moneyness"].notna() & cleaned[
        "moneyness"
    ].between(config.moneyness_min * 0.9, config.moneyness_max * 1.1)

    cleaned["surface_eligible"] = (
        cleaned["valid_bid_ask"]
        & cleaned["valid_mid"]
        & cleaned["valid_iv"]
        & cleaned["valid_dte"]
        & cleaned["valid_spread"]
        & cleaned["valid_moneyness"]
    )
    cleaned["rejection_reasons"] = _join_reasons(
        cleaned,
        [
            ("valid_bid_ask", "invalid_bid_ask"),
            ("valid_mid", "invalid_mid"),
            ("valid_iv", "invalid_iv"),
            ("valid_dte", "invalid_dte"),
            ("valid_oi", "low_open_interest"),
            ("valid_volume", "invalid_volume"),
            ("valid_spread", "spread_too_wide"),
            ("valid_moneyness", "out_of_moneyness_range"),
        ],
    )
    return cleaned
