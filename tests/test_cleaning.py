import math

import pandas as pd

from volarb.config import build_config
from volarb.data.cleaner import clean_option_chain
from volarb.pricing.black_scholes import bs_price


def test_invalid_bid_ask_rejected():
    config = build_config("balanced")
    df = pd.DataFrame(
        [
            {
                "ticker": "TEST",
                "quote_date": "2025-01-02",
                "expiration": "2025-02-01",
                "dte": 30,
                "option_type": "call",
                "strike": 100,
                "bid": 0.0,
                "ask": 1.0,
                "last": 0.5,
                "volume": 10,
                "open_interest": 50,
                "market_iv": 0.2,
                "contract_symbol": "TESTC100",
                "spot": 100,
            }
        ]
    )
    cleaned = clean_option_chain(df, config)
    assert not cleaned.loc[0, "valid_bid_ask"]
    assert "invalid_bid_ask" in cleaned.loc[0, "rejection_reasons"]


def test_wide_spread_rejected():
    config = build_config("balanced", max_proportional_spread=0.05)
    df = pd.DataFrame(
        [
            {
                "ticker": "TEST",
                "quote_date": "2025-01-02",
                "expiration": "2025-02-01",
                "dte": 30,
                "option_type": "call",
                "strike": 100,
                "bid": 1.0,
                "ask": 2.0,
                "last": 1.5,
                "volume": 10,
                "open_interest": 50,
                "market_iv": 0.2,
                "contract_symbol": "TESTC100",
                "spot": 100,
            }
        ]
    )
    cleaned = clean_option_chain(df, config)
    assert not cleaned.loc[0, "valid_spread"]


def test_missing_iv_handled():
    config = build_config("balanced")
    df = pd.DataFrame(
        [
            {
                "ticker": "TEST",
                "quote_date": "2025-01-02",
                "expiration": "2025-02-01",
                "dte": 30,
                "option_type": "call",
                "strike": 100,
                "bid": 2.0,
                "ask": 2.2,
                "last": 2.1,
                "volume": 10,
                "open_interest": 50,
                "market_iv": None,
                "contract_symbol": "TESTC100",
                "spot": 100,
            }
        ]
    )
    cleaned = clean_option_chain(df, config)
    assert cleaned.loc[0, "market_iv"] > 0
    assert cleaned.loc[0, "valid_iv"]


def test_vendor_iv_is_replaced_with_mid_recomputed_iv():
    config = build_config("balanced")
    fair_mid = bs_price(
        100, 100, 30 / 365, config.risk_free_rate, config.dividend_yield, 0.20, "call"
    )
    df = pd.DataFrame(
        [
            {
                "ticker": "TEST",
                "quote_date": "2025-01-02",
                "expiration": "2025-02-01",
                "dte": 30,
                "option_type": "call",
                "strike": 100,
                "bid": fair_mid - 0.05,
                "ask": fair_mid + 0.05,
                "last": fair_mid,
                "volume": 10,
                "open_interest": 50,
                "market_iv": 0.80,
                "contract_symbol": "TESTC100",
                "spot": 100,
            }
        ]
    )

    cleaned = clean_option_chain(df, config)

    assert abs(cleaned.loc[0, "market_iv"] - 0.20) < 1e-6
    assert cleaned.loc[0, "vendor_market_iv"] == 0.80
    assert cleaned.loc[0, "market_iv_source"] == "mid_recomputed"


def test_model_inconsistent_mid_rejects_vendor_iv():
    config = build_config("balanced")
    df = pd.DataFrame(
        [
            {
                "ticker": "TEST",
                "quote_date": "2025-01-02",
                "expiration": "2025-02-01",
                "dte": 30,
                "option_type": "call",
                "strike": 90,
                "bid": 9.0,
                "ask": 9.2,
                "last": 9.1,
                "volume": 10,
                "open_interest": 50,
                "market_iv": 0.30,
                "contract_symbol": "TESTC90",
                "spot": 100,
            }
        ]
    )

    cleaned = clean_option_chain(df, config)

    assert pd.isna(cleaned.loc[0, "market_iv"])
    assert not cleaned.loc[0, "valid_iv"]
    assert cleaned.loc[0, "market_iv_source"] == "mid_recompute_failed"


def test_put_call_parity_forward_drives_mid_recomputed_iv():
    config = build_config("balanced", dividend_yield=0.0)
    actual_q = 0.02
    T = 30 / 365
    call_mid = bs_price(100, 100, T, config.risk_free_rate, actual_q, 0.20, "call")
    put_mid = bs_price(100, 100, T, config.risk_free_rate, actual_q, 0.20, "put")
    df = pd.DataFrame(
        [
            {
                "ticker": "TEST",
                "quote_date": "2025-01-02",
                "expiration": "2025-02-01",
                "dte": 30,
                "option_type": "call",
                "strike": 100,
                "bid": call_mid - 0.01,
                "ask": call_mid + 0.01,
                "last": call_mid,
                "volume": 10,
                "open_interest": 50,
                "market_iv": None,
                "contract_symbol": "TESTC100",
                "spot": 100,
            },
            {
                "ticker": "TEST",
                "quote_date": "2025-01-02",
                "expiration": "2025-02-01",
                "dte": 30,
                "option_type": "put",
                "strike": 100,
                "bid": put_mid - 0.01,
                "ask": put_mid + 0.01,
                "last": put_mid,
                "volume": 10,
                "open_interest": 50,
                "market_iv": None,
                "contract_symbol": "TESTP100",
                "spot": 100,
            },
        ]
    )

    cleaned = clean_option_chain(df, config)
    expected_forward = 100 * math.exp((config.risk_free_rate - actual_q) * T)

    assert cleaned["forward_source"].eq("put_call_parity").all()
    assert abs(cleaned.loc[0, "pricing_forward"] - expected_forward) < 1e-10
    assert abs(cleaned.loc[0, "pricing_dividend_yield"] - actual_q) < 1e-10
    assert cleaned["market_iv"].sub(0.20).abs().max() < 1e-6
