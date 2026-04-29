import numpy as np
import pandas as pd

from volarb.config import build_config
from volarb.surface.fitter import FairVolSurface


def test_surface_fits_on_sample_data(prepared_chain, config):
    surface = FairVolSurface(config).fit(prepared_chain)
    assert surface.fit_diagnostics["num_fit_rows"] >= config.surface_min_points


def test_predict_iv_returns_finite_positive_values(prepared_chain, config):
    surface = FairVolSurface(config).fit(prepared_chain)
    predictions = surface.predict_iv(
        prepared_chain["log_moneyness"].head(5).to_numpy(),
        prepared_chain["T"].head(5).to_numpy(),
    )
    assert np.isfinite(predictions).all()
    assert (predictions > 0).all()


def test_insufficient_data_produces_clean_warning_not_crash():
    config = build_config("balanced", surface_min_points=20)
    tiny = pd.DataFrame(
        {
            "surface_eligible": [True, True],
            "option_type": ["call", "put"],
            "strike": [100.0, 100.0],
            "forward": [101.0, 101.0],
            "log_moneyness": [-0.01, 0.01],
            "T": [0.1, 0.1],
            "total_variance": [0.05, 0.052],
            "market_iv": [0.22, 0.23],
        }
    )
    surface = FairVolSurface(config).fit(tiny)
    assert not surface.fit_diagnostics["fit_success"]
    assert surface.fit_diagnostics["warnings"]
    prediction = surface.predict_iv(np.array([0.0]), np.array([0.1]))
    assert prediction.shape == (1,)
