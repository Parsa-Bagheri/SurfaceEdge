import math

import pandas as pd

from volarb.config import build_config
from volarb.surface.coordinates import add_surface_coordinates


def test_forward_price_computed_correctly():
    config = build_config("balanced")
    df = pd.DataFrame([{"dte": 30, "spot": 100.0, "strike": 105.0, "market_iv": 0.2}])
    enriched = add_surface_coordinates(df, config)
    expected = 100.0 * math.exp(
        (config.risk_free_rate - config.dividend_yield) * (30 / 365)
    )
    assert abs(enriched.loc[0, "forward"] - expected) < 1e-10


def test_log_moneyness_computed_correctly():
    config = build_config("balanced")
    df = pd.DataFrame([{"dte": 30, "spot": 100.0, "strike": 105.0, "market_iv": 0.2}])
    enriched = add_surface_coordinates(df, config)
    expected = math.log(105.0 / enriched.loc[0, "forward"])
    assert abs(enriched.loc[0, "log_moneyness"] - expected) < 1e-10


def test_total_variance_computed_correctly():
    config = build_config("balanced")
    df = pd.DataFrame([{"dte": 30, "spot": 100.0, "strike": 105.0, "market_iv": 0.2}])
    enriched = add_surface_coordinates(df, config)
    expected = (0.2**2) * (30 / 365)
    assert abs(enriched.loc[0, "total_variance"] - expected) < 1e-10


def test_pricing_forward_overrides_config_forward():
    config = build_config("balanced", dividend_yield=0.0)
    df = pd.DataFrame(
        [
            {
                "dte": 30,
                "spot": 100.0,
                "strike": 105.0,
                "market_iv": 0.2,
                "pricing_forward": 99.5,
            }
        ]
    )

    enriched = add_surface_coordinates(df, config)

    assert enriched.loc[0, "forward"] == 99.5
    assert abs(enriched.loc[0, "log_moneyness"] - math.log(105.0 / 99.5)) < 1e-10
