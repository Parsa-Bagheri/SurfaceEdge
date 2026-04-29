import json

import pandas as pd

from volarb.config import build_config
from volarb.rv.trade_builder import build_trade_ideas


def _row(
    contract_symbol: str,
    option_type: str,
    strike: float,
    richness: str,
    mid: float,
    bid: float,
    ask: float,
    edge: float = 0.40,
):
    fair_price = mid - edge if richness == "rich" else mid + edge
    return {
        "ticker": "TEST",
        "quote_date": pd.Timestamp("2025-01-02"),
        "expiration": pd.Timestamp("2025-02-01"),
        "dte": 30,
        "option_type": option_type,
        "strike": strike,
        "contract_symbol": contract_symbol,
        "mid": mid,
        "bid": bid,
        "ask": ask,
        "half_spread": (ask - bid) / 2,
        "proportional_spread": (ask - bid) / ((ask + bid) / 2),
        "liquidity_pass": True,
        "fair_price": fair_price,
        "abs_dollar_edge": edge,
        "dollar_edge": edge if richness == "rich" else -edge,
        "richness_direction": richness,
        "iv_residual": 0.05 if richness == "rich" else -0.05,
        "residual_z": 3.0,
        "confidence_bucket": "HIGH",
        "signal_score": 1.2,
        "delta": 0.50 if option_type == "call" else -0.50,
        "gamma": 0.02,
        "vega": 0.12,
    }


def test_rich_call_creates_short_call_spread():
    config = build_config("balanced", max_proportional_spread=0.2)
    candidate = pd.DataFrame([_row("RCALL", "call", 100, "rich", 2.00, 1.95, 2.05)])
    wing = pd.DataFrame(
        [_row("RCALLW", "call", 105, "rich", 1.00, 0.95, 1.05, edge=0.0)]
    )
    trades = build_trade_ideas(
        candidate, pd.concat([candidate, wing], ignore_index=True), config
    )
    assert trades.loc[0, "strategy_type"] == "short_call_vertical"


def test_cheap_call_creates_long_call_spread():
    config = build_config("balanced", max_proportional_spread=0.2)
    candidate = pd.DataFrame([_row("CCALL", "call", 100, "cheap", 2.00, 1.95, 2.05)])
    wing = pd.DataFrame(
        [_row("CCALLW", "call", 105, "cheap", 1.00, 0.95, 1.05, edge=0.0)]
    )
    trades = build_trade_ideas(
        candidate, pd.concat([candidate, wing], ignore_index=True), config
    )
    assert trades.loc[0, "strategy_type"] == "long_call_vertical"


def test_rich_put_creates_short_put_spread():
    config = build_config("balanced", max_proportional_spread=0.2)
    candidate = pd.DataFrame([_row("RPUT", "put", 105, "rich", 2.00, 1.95, 2.05)])
    wing = pd.DataFrame([_row("RPUTW", "put", 100, "rich", 1.00, 0.95, 1.05, edge=0.0)])
    trades = build_trade_ideas(
        candidate, pd.concat([candidate, wing], ignore_index=True), config
    )
    assert trades.loc[0, "strategy_type"] == "short_put_vertical"


def test_cheap_put_creates_long_put_spread():
    config = build_config("balanced", max_proportional_spread=0.2)
    candidate = pd.DataFrame([_row("CPUT", "put", 105, "cheap", 2.00, 1.95, 2.05)])
    wing = pd.DataFrame(
        [_row("CPUTW", "put", 100, "cheap", 1.00, 0.95, 1.05, edge=0.0)]
    )
    trades = build_trade_ideas(
        candidate, pd.concat([candidate, wing], ignore_index=True), config
    )
    assert trades.loc[0, "strategy_type"] == "long_put_vertical"


def test_every_spread_has_max_loss():
    config = build_config("balanced", max_proportional_spread=0.2)
    candidate = pd.DataFrame([_row("RCALL", "call", 100, "rich", 2.00, 1.95, 2.05)])
    wing = pd.DataFrame(
        [_row("RCALLW", "call", 105, "rich", 1.00, 0.95, 1.05, edge=0.0)]
    )
    trades = build_trade_ideas(
        candidate, pd.concat([candidate, wing], ignore_index=True), config
    )
    assert trades.loc[0, "max_loss"] >= 0


def test_no_naked_short_trades_created():
    config = build_config("balanced", max_proportional_spread=0.2)
    candidate = pd.DataFrame([_row("RCALL", "call", 100, "rich", 2.00, 1.95, 2.05)])
    wing = pd.DataFrame(
        [_row("RCALLW", "call", 105, "rich", 1.00, 0.95, 1.05, edge=0.0)]
    )
    trades = build_trade_ideas(
        candidate, pd.concat([candidate, wing], ignore_index=True), config
    )
    legs = json.loads(trades.loc[0, "legs"])
    assert len(legs) == 2
    assert {leg["action"] for leg in legs} == {"buy", "sell"}


def test_wing_edge_is_included_in_vertical_edge():
    config = build_config("balanced", max_proportional_spread=0.2)
    candidate = pd.DataFrame(
        [_row("CCALL", "call", 100, "cheap", 2.00, 1.95, 2.05, edge=0.40)]
    )
    wing = pd.DataFrame(
        [_row("CCALLW", "call", 105, "cheap", 1.00, 0.95, 1.05, edge=0.40)]
    )

    trades = build_trade_ideas(
        candidate, pd.concat([candidate, wing], ignore_index=True), config
    )

    assert trades.empty
