import math

from volarb.pricing.black_scholes import bs_price


def test_call_price_positive():
    assert bs_price(100, 100, 30 / 365, 0.04, 0.0, 0.2, "call") > 0


def test_put_price_positive():
    assert bs_price(100, 100, 30 / 365, 0.04, 0.0, 0.2, "put") > 0


def test_put_call_parity_approximate():
    call_price = bs_price(100, 100, 30 / 365, 0.04, 0.0, 0.2, "call")
    put_price = bs_price(100, 100, 30 / 365, 0.04, 0.0, 0.2, "put")
    lhs = call_price - put_price
    rhs = 100 - 100 * math.exp(-0.04 * (30 / 365))
    assert abs(lhs - rhs) < 1e-4


def test_call_price_increases_with_spot():
    low_spot = bs_price(95, 100, 30 / 365, 0.04, 0.0, 0.2, "call")
    high_spot = bs_price(105, 100, 30 / 365, 0.04, 0.0, 0.2, "call")
    assert high_spot > low_spot


def test_call_price_decreases_with_strike():
    low_strike = bs_price(100, 95, 30 / 365, 0.04, 0.0, 0.2, "call")
    high_strike = bs_price(100, 105, 30 / 365, 0.04, 0.0, 0.2, "call")
    assert low_strike > high_strike


def test_put_price_increases_with_strike():
    low_strike = bs_price(100, 95, 30 / 365, 0.04, 0.0, 0.2, "put")
    high_strike = bs_price(100, 105, 30 / 365, 0.04, 0.0, 0.2, "put")
    assert high_strike > low_strike
