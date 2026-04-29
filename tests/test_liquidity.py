import pandas as pd

from volarb.config import build_config
from volarb.rv.liquidity import apply_liquidity_filters


def _base_row():
    return {
        "option_type": "call",
        "strike": 105,
        "forward": 100,
        "bid": 1.00,
        "ask": 1.05,
        "mid": 1.025,
        "proportional_spread": 0.0488,
        "open_interest": 200,
        "volume": 10,
        "dte": 30,
        "moneyness": 1.0,
        "market_iv": 0.22,
        "fair_iv": 0.21,
        "delta": 0.5,
        "vega": 0.1,
    }


def test_low_oi_rejected():
    config = build_config(
        "balanced", min_open_interest=100, max_proportional_spread=0.1
    )
    row = _base_row()
    row["open_interest"] = 20
    df = apply_liquidity_filters(pd.DataFrame([row]), config)
    assert not df.loc[0, "liquidity_pass"]
    assert "low_open_interest" in df.loc[0, "liquidity_rejection_reasons"]


def test_high_spread_rejected():
    config = build_config("balanced", max_proportional_spread=0.05)
    row = _base_row()
    row["proportional_spread"] = 0.20
    df = apply_liquidity_filters(pd.DataFrame([row]), config)
    assert not df.loc[0, "liquidity_pass"]
    assert "spread_too_wide" in df.loc[0, "liquidity_rejection_reasons"]


def test_valid_liquid_row_passes():
    config = build_config(
        "balanced", min_open_interest=100, max_proportional_spread=0.1
    )
    df = apply_liquidity_filters(pd.DataFrame([_base_row()]), config)
    assert df.loc[0, "liquidity_pass"]
    assert 0 <= df.loc[0, "liquidity_score"] <= 1


def test_itm_candidate_rejected_by_default():
    config = build_config(
        "balanced", min_open_interest=100, max_proportional_spread=0.1
    )
    row = _base_row()
    row["strike"] = 95

    df = apply_liquidity_filters(pd.DataFrame([row]), config)

    assert not df.loc[0, "liquidity_pass"]
    assert "not_otm_candidate" in df.loc[0, "liquidity_rejection_reasons"]


def test_itm_candidate_allowed_when_configured():
    config = build_config(
        "balanced",
        min_open_interest=100,
        max_proportional_spread=0.1,
        use_otm_only_for_candidates=False,
    )
    row = _base_row()
    row["strike"] = 95

    df = apply_liquidity_filters(pd.DataFrame([row]), config)

    assert df.loc[0, "liquidity_pass"]
