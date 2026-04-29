import pandas as pd

from volarb.config import build_config
from volarb.rv.scoring import score_candidates


def test_candidate_must_satisfy_zscore_and_net_edge_thresholds():
    config = build_config("balanced")
    df = pd.DataFrame(
        [
            {
                "liquidity_pass": True,
                "residual_z": 2.5,
                "net_edge": 0.03,
                "liquidity_score": 0.8,
                "fair_price": 1.0,
                "market_price": 1.1,
                "fair_iv": 0.2,
                "market_iv": 0.24,
                "proportional_spread": 0.04,
                "open_interest": 600,
            },
            {
                "liquidity_pass": True,
                "residual_z": 1.0,
                "net_edge": 0.03,
                "liquidity_score": 0.7,
                "fair_price": 1.0,
                "market_price": 1.1,
                "fair_iv": 0.2,
                "market_iv": 0.24,
                "proportional_spread": 0.04,
                "open_interest": 600,
            },
        ]
    )
    scored = score_candidates(df, config)
    assert scored.loc[0, "candidate_flag"]
    assert not scored.loc[1, "candidate_flag"]


def test_candidates_sorted_by_signal_score():
    config = build_config("balanced")
    df = pd.DataFrame(
        [
            {
                "liquidity_pass": True,
                "residual_z": 2.0,
                "net_edge": 0.02,
                "liquidity_score": 0.5,
                "fair_price": 1.0,
                "market_price": 1.1,
                "fair_iv": 0.2,
                "market_iv": 0.24,
                "proportional_spread": 0.06,
                "open_interest": 200,
            },
            {
                "liquidity_pass": True,
                "residual_z": 3.0,
                "net_edge": 0.03,
                "liquidity_score": 0.8,
                "fair_price": 1.0,
                "market_price": 1.1,
                "fair_iv": 0.2,
                "market_iv": 0.24,
                "proportional_spread": 0.04,
                "open_interest": 600,
            },
        ]
    )
    scored = score_candidates(df, config)
    assert scored.loc[0, "signal_score"] >= scored.loc[1, "signal_score"]
