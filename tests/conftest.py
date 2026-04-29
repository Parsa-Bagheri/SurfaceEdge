from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from volarb.config import build_config
from volarb.data.cleaner import clean_option_chain
from volarb.surface.coordinates import add_surface_coordinates


@pytest.fixture
def config():
    return build_config(
        "balanced",
        surface_min_points=6,
        min_open_interest=10,
        min_volume=0,
        max_proportional_spread=0.2,
    )


@pytest.fixture
def sample_chain_df() -> pd.DataFrame:
    path = Path(__file__).parent / "fixtures" / "sample_chain.csv"
    return pd.read_csv(path, parse_dates=["quote_date", "expiration"])


@pytest.fixture
def prepared_chain(sample_chain_df: pd.DataFrame, config):
    cleaned = clean_option_chain(sample_chain_df, config)
    return add_surface_coordinates(cleaned, config)
