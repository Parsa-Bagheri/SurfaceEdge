from __future__ import annotations

from dataclasses import dataclass


PROFILE_OVERRIDES = {
    "balanced": {
        "dte_min": 7,
        "dte_max": 60,
        "max_proportional_spread": 0.08,
        "min_open_interest": 100,
        "min_volume": 1,
        "min_abs_residual_z": 2.0,
        "min_net_edge": 0.01,
    },
    "conservative": {
        "dte_min": 14,
        "dte_max": 45,
        "max_proportional_spread": 0.05,
        "min_open_interest": 500,
        "min_volume": 10,
        "min_abs_residual_z": 2.5,
        "min_net_edge": 0.03,
    },
    "exploratory": {
        "dte_min": 3,
        "dte_max": 120,
        "max_proportional_spread": 0.15,
        "min_open_interest": 25,
        "min_volume": 0,
        "min_abs_residual_z": 1.5,
        "min_net_edge": 0.00,
    },
}


@dataclass(slots=True)
class ScannerConfig:
    mode: str = "balanced"

    dte_min: int = 7
    dte_max: int = 60

    moneyness_min: float = 0.80
    moneyness_max: float = 1.20

    max_proportional_spread: float = 0.08
    min_open_interest: int = 100
    min_volume: int = 1

    min_abs_residual_z: float = 2.0
    min_net_edge: float = 0.01

    min_vega: float = 0.001

    risk_free_rate: float = 0.045
    dividend_yield: float = 0.0

    max_iv: float = 5.0
    min_iv: float = 0.01

    surface_min_points: int = 20

    use_otm_only_for_surface: bool = True
    use_otm_only_for_candidates: bool = True
    use_total_variance_fit: bool = True

    @classmethod
    def from_mode(cls, mode: str = "balanced", **overrides: object) -> "ScannerConfig":
        normalized_mode = mode.lower().strip()
        if normalized_mode not in PROFILE_OVERRIDES:
            raise ValueError(f"Unsupported mode: {mode}")

        config = cls(mode=normalized_mode)
        for field_name, value in PROFILE_OVERRIDES[normalized_mode].items():
            setattr(config, field_name, value)

        for field_name, value in overrides.items():
            if value is None:
                continue
            if not hasattr(config, field_name):
                raise AttributeError(f"Unknown config field: {field_name}")
            setattr(config, field_name, value)

        return config


def build_config(mode: str = "balanced", **overrides: object) -> ScannerConfig:
    return ScannerConfig.from_mode(mode=mode, **overrides)
