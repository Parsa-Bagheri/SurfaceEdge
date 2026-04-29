import pandas as pd

from volarb.config import build_config
from volarb.pricing.greeks import add_greeks, bs_delta, bs_gamma, bs_vega


def test_vega_positive():
    assert bs_vega(100, 100, 30 / 365, 0.03, 0.0, 0.2) > 0


def test_gamma_positive():
    assert bs_gamma(100, 100, 30 / 365, 0.03, 0.0, 0.2) > 0


def test_call_delta_between_zero_and_one():
    delta = bs_delta(100, 100, 30 / 365, 0.03, 0.0, 0.2, "call")
    assert 0 < delta < 1


def test_put_delta_between_negative_one_and_zero():
    delta = bs_delta(100, 100, 30 / 365, 0.03, 0.0, 0.2, "put")
    assert -1 < delta < 0


def test_add_greeks_uses_pricing_dividend_yield():
    config = build_config("balanced", dividend_yield=0.0)
    df = pd.DataFrame(
        [
            {
                "spot": 100.0,
                "strike": 100.0,
                "T": 30 / 365,
                "option_type": "call",
                "market_iv": 0.2,
                "pricing_dividend_yield": 0.02,
            }
        ]
    )

    greeks = add_greeks(df, config)

    expected = bs_delta(100, 100, 30 / 365, config.risk_free_rate, 0.02, 0.2, "call")
    assert abs(greeks.loc[0, "delta"] - expected) < 1e-12
