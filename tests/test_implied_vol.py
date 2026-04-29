import math

from volarb.pricing.black_scholes import bs_price
from volarb.pricing.implied_vol import implied_vol


def test_recover_iv_from_known_bs_price():
    sigma = 0.27
    price = bs_price(100, 100, 30 / 365, 0.03, 0.0, sigma, "call")
    recovered = implied_vol(price, 100, 100, 30 / 365, 0.03, 0.0, "call")
    assert abs(recovered - sigma) < 1e-6


def test_return_nan_for_impossible_price():
    impossible = implied_vol(150, 100, 100, 30 / 365, 0.03, 0.0, "call")
    assert math.isnan(impossible)
