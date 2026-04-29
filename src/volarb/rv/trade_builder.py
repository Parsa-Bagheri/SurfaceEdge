from __future__ import annotations

import json

import numpy as np
import pandas as pd

from volarb.config import ScannerConfig


def _wing_candidates(
    candidate: pd.Series, full_chain: pd.DataFrame, config: ScannerConfig
) -> pd.DataFrame:
    same_slice = full_chain[
        (full_chain["expiration"] == candidate["expiration"])
        & (full_chain["option_type"] == candidate["option_type"])
        & (full_chain["contract_symbol"] != candidate["contract_symbol"])
    ].copy()
    if same_slice.empty:
        return same_slice

    if candidate["option_type"] == "call":
        same_slice = same_slice[same_slice["strike"] > candidate["strike"]]
        same_slice = same_slice.sort_values("strike")
    else:
        same_slice = same_slice[same_slice["strike"] < candidate["strike"]]
        same_slice = same_slice.sort_values("strike", ascending=False)

    basic_liquid = (
        same_slice["bid"].notna()
        & same_slice["ask"].notna()
        & (same_slice["bid"] > 0)
        & (same_slice["ask"] > same_slice["bid"])
        & same_slice["mid"].notna()
        & (same_slice["mid"] > 0)
        & same_slice["proportional_spread"]
        .fillna(np.inf)
        .le(max(config.max_proportional_spread * 1.25, 0.15))
    )
    if "liquidity_pass" in same_slice.columns:
        same_slice = same_slice[
            same_slice["liquidity_pass"].fillna(False) | basic_liquid
        ]
    else:
        same_slice = same_slice[basic_liquid]
    return same_slice


def _leg_payload(action: str, row: pd.Series) -> dict[str, object]:
    return {
        "action": action,
        "option_type": row["option_type"],
        "strike": float(row["strike"]),
        "expiration": str(pd.Timestamp(row["expiration"]).date()),
        "mid": float(row["mid"]),
        "bid": float(row["bid"]),
        "ask": float(row["ask"]),
        "quantity": 1,
    }


def _net_greek(
    candidate: pd.Series,
    wing: pd.Series,
    candidate_action: str,
    wing_action: str,
    greek: str,
) -> float:
    action_sign = {"buy": 1.0, "sell": -1.0}
    candidate_value = (
        float(candidate.get(greek, np.nan))
        if np.isfinite(candidate.get(greek, np.nan))
        else 0.0
    )
    wing_value = (
        float(wing.get(greek, np.nan)) if np.isfinite(wing.get(greek, np.nan)) else 0.0
    )
    return (
        action_sign[candidate_action] * candidate_value
        + action_sign[wing_action] * wing_value
    )


def _position_value(
    candidate: pd.Series,
    wing: pd.Series,
    candidate_action: str,
    wing_action: str,
    column: str,
) -> float:
    action_sign = {"buy": 1.0, "sell": -1.0}
    candidate_value = float(candidate.get(column, np.nan))
    wing_value = float(wing.get(column, np.nan))
    if not np.isfinite(candidate_value) or not np.isfinite(wing_value):
        return np.nan
    return (
        action_sign[candidate_action] * candidate_value
        + action_sign[wing_action] * wing_value
    )


def build_trade_ideas(
    candidates: pd.DataFrame, full_chain: pd.DataFrame, config: ScannerConfig
) -> pd.DataFrame:
    empty_frame = pd.DataFrame(
        columns=[
            "ticker",
            "quote_date",
            "expiration",
            "dte",
            "strategy_type",
            "underlying_signal_contract",
            "legs",
            "entry_mid",
            "entry_conservative",
            "estimated_spread_cost",
            "gross_edge",
            "net_edge",
            "max_profit",
            "max_loss",
            "breakeven",
            "net_delta",
            "net_gamma",
            "net_vega",
            "rationale",
            "rationale_short",
            "confidence_bucket",
            "signal_score",
        ]
    )
    if candidates.empty:
        return empty_frame

    records: list[dict[str, object]] = []
    for _, candidate in candidates.iterrows():
        wings = _wing_candidates(candidate, full_chain, config)
        if wings.empty:
            continue

        wing = wings.iloc[0]

        if (
            candidate["option_type"] == "call"
            and candidate["richness_direction"] == "rich"
        ):
            strategy_type = "short_call_vertical"
            candidate_action, wing_action = "sell", "buy"
            lower_strike, higher_strike = (
                float(candidate["strike"]),
                float(wing["strike"]),
            )
            entry_mid = float(candidate["mid"] - wing["mid"])
            entry_conservative = float(candidate["bid"] - wing["ask"])
            width = higher_strike - lower_strike
            max_profit = entry_mid
            max_loss = width - entry_mid
            breakeven = lower_strike + entry_mid
        elif (
            candidate["option_type"] == "call"
            and candidate["richness_direction"] == "cheap"
        ):
            strategy_type = "long_call_vertical"
            candidate_action, wing_action = "buy", "sell"
            lower_strike, higher_strike = (
                float(candidate["strike"]),
                float(wing["strike"]),
            )
            entry_mid = float(candidate["mid"] - wing["mid"])
            entry_conservative = float(candidate["ask"] - wing["bid"])
            width = higher_strike - lower_strike
            max_loss = entry_mid
            max_profit = width - entry_mid
            breakeven = lower_strike + entry_mid
        elif (
            candidate["option_type"] == "put"
            and candidate["richness_direction"] == "rich"
        ):
            strategy_type = "short_put_vertical"
            candidate_action, wing_action = "sell", "buy"
            higher_strike, lower_strike = (
                float(candidate["strike"]),
                float(wing["strike"]),
            )
            entry_mid = float(candidate["mid"] - wing["mid"])
            entry_conservative = float(candidate["bid"] - wing["ask"])
            width = higher_strike - lower_strike
            max_profit = entry_mid
            max_loss = width - entry_mid
            breakeven = higher_strike - entry_mid
        elif (
            candidate["option_type"] == "put"
            and candidate["richness_direction"] == "cheap"
        ):
            strategy_type = "long_put_vertical"
            candidate_action, wing_action = "buy", "sell"
            higher_strike, lower_strike = (
                float(candidate["strike"]),
                float(wing["strike"]),
            )
            entry_mid = float(candidate["mid"] - wing["mid"])
            entry_conservative = float(candidate["ask"] - wing["bid"])
            width = higher_strike - lower_strike
            max_loss = entry_mid
            max_profit = width - entry_mid
            breakeven = higher_strike - entry_mid
        else:
            continue

        position_market_value = _position_value(
            candidate, wing, candidate_action, wing_action, "mid"
        )
        position_fair_value = _position_value(
            candidate, wing, candidate_action, wing_action, "fair_price"
        )
        if not np.isfinite(position_market_value) or not np.isfinite(
            position_fair_value
        ):
            continue

        estimated_spread_cost = float(candidate["half_spread"] + wing["half_spread"])
        gross_edge = float(position_fair_value - position_market_value)
        net_edge = float(gross_edge - estimated_spread_cost)

        if width <= 0 or entry_mid <= 0 or max_profit < 0 or max_loss < 0:
            continue
        if net_edge <= 0:
            continue

        rationale = (
            f"{candidate['option_type'].title()} looks {candidate['richness_direction']} versus the fitted surface "
            f"(IV residual {candidate['iv_residual']:.4f}, z {candidate['residual_z']:.2f}); "
            f"{strategy_type.replace('_', ' ')} caps risk with the {wing['strike']:.2f} wing."
        )
        records.append(
            {
                "ticker": candidate["ticker"],
                "quote_date": candidate["quote_date"],
                "expiration": candidate["expiration"],
                "dte": int(candidate["dte"]),
                "strategy_type": strategy_type,
                "underlying_signal_contract": candidate["contract_symbol"],
                "legs": json.dumps(
                    [
                        _leg_payload(candidate_action, candidate),
                        _leg_payload(wing_action, wing),
                    ]
                ),
                "entry_mid": entry_mid,
                "entry_conservative": entry_conservative,
                "estimated_spread_cost": estimated_spread_cost,
                "gross_edge": gross_edge,
                "net_edge": net_edge,
                "max_profit": float(max_profit),
                "max_loss": float(max_loss),
                "breakeven": float(breakeven),
                "net_delta": _net_greek(
                    candidate, wing, candidate_action, wing_action, "delta"
                ),
                "net_gamma": _net_greek(
                    candidate, wing, candidate_action, wing_action, "gamma"
                ),
                "net_vega": _net_greek(
                    candidate, wing, candidate_action, wing_action, "vega"
                ),
                "rationale": rationale,
                "rationale_short": rationale[:100],
                "confidence_bucket": candidate["confidence_bucket"],
                "signal_score": float(candidate["signal_score"]),
            }
        )

    if not records:
        return empty_frame
    return (
        pd.DataFrame(records)
        .sort_values("signal_score", ascending=False)
        .reset_index(drop=True)
    )
