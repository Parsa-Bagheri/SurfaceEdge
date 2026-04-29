import math

import pandas as pd

from volarb.config import build_config
from volarb.pricing.black_scholes import bs_price
from volarb.rv.residuals import compute_residuals


class DummySurface:
    def predict_iv(self, log_moneyness, _T):
        return [0.20 for _ in range(len(log_moneyness))]


def test_positive_market_iv_minus_fair_iv_gives_positive_iv_residual():
    config = build_config("balanced")
    fair_price = bs_price(
        100, 100, 30 / 365, config.risk_free_rate, config.dividend_yield, 0.20, "call"
    )
    df = pd.DataFrame(
        [
            {
                "expiration": pd.Timestamp("2025-02-01"),
                "log_moneyness": 0.0,
                "T": 30 / 365,
                "mid": fair_price + 0.30,
                "half_spread": 0.05,
                "spot": 100.0,
                "strike": 100.0,
                "option_type": "call",
                "market_iv": 0.25,
            }
        ]
    )
    residuals = compute_residuals(df, DummySurface(), config)
    assert residuals.loc[0, "iv_residual"] > 0


def test_market_price_above_fair_price_gives_rich_direction():
    config = build_config("balanced")
    fair_price = bs_price(
        100, 100, 30 / 365, config.risk_free_rate, config.dividend_yield, 0.20, "call"
    )
    df = pd.DataFrame(
        [
            {
                "expiration": pd.Timestamp("2025-02-01"),
                "log_moneyness": 0.0,
                "T": 30 / 365,
                "mid": fair_price + 0.30,
                "half_spread": 0.05,
                "spot": 100.0,
                "strike": 100.0,
                "option_type": "call",
                "market_iv": 0.25,
            }
        ]
    )
    residuals = compute_residuals(df, DummySurface(), config)
    assert residuals.loc[0, "richness_direction"] == "rich"


def test_net_edge_subtracts_half_spread():
    config = build_config("balanced")
    fair_price = bs_price(
        100, 100, 30 / 365, config.risk_free_rate, config.dividend_yield, 0.20, "call"
    )
    df = pd.DataFrame(
        [
            {
                "expiration": pd.Timestamp("2025-02-01"),
                "log_moneyness": 0.0,
                "T": 30 / 365,
                "mid": fair_price + 0.30,
                "half_spread": 0.05,
                "spot": 100.0,
                "strike": 100.0,
                "option_type": "call",
                "market_iv": 0.25,
            }
        ]
    )
    residuals = compute_residuals(df, DummySurface(), config)
    expected = abs((fair_price + 0.30) - fair_price) - 0.05
    assert math.isclose(residuals.loc[0, "net_edge"], expected, rel_tol=0, abs_tol=1e-8)


def test_tiny_mad_falls_back_to_standard_deviation_for_zscore():
    config = build_config("balanced")
    fair_price = bs_price(
        100, 100, 30 / 365, config.risk_free_rate, config.dividend_yield, 0.20, "call"
    )
    rows = []
    for idx, market_iv in enumerate(
        [0.2000000000000001, 0.2000000000000002, 0.2000000000000003, 0.30]
    ):
        rows.append(
            {
                "expiration": pd.Timestamp("2025-02-01"),
                "log_moneyness": 0.0,
                "T": 30 / 365,
                "mid": fair_price,
                "half_spread": 0.05,
                "spot": 100.0,
                "strike": 100.0 + idx,
                "option_type": "call",
                "market_iv": market_iv,
            }
        )

    residuals = compute_residuals(pd.DataFrame(rows), DummySurface(), config)

    assert residuals["residual_z"].abs().max() < 10


def test_fair_price_uses_parity_implied_dividend_yield():
    config = build_config("balanced", dividend_yield=0.0)
    T = 30 / 365
    parity_q = 0.02
    fair_price = bs_price(100, 100, T, config.risk_free_rate, parity_q, 0.20, "call")
    df = pd.DataFrame(
        [
            {
                "expiration": pd.Timestamp("2025-02-01"),
                "log_moneyness": 0.0,
                "T": T,
                "mid": fair_price,
                "half_spread": 0.05,
                "spot": 100.0,
                "strike": 100.0,
                "option_type": "call",
                "market_iv": 0.20,
                "pricing_dividend_yield": parity_q,
            }
        ]
    )

    residuals = compute_residuals(df, DummySurface(), config)

    assert abs(residuals.loc[0, "dollar_edge"]) < 1e-10
