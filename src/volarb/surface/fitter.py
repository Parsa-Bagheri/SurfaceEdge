from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

from volarb.config import ScannerConfig


@dataclass
class FairVolSurface:
    config: ScannerConfig
    linear_model: Any | None = None
    nearest_model: Any | None = None
    target_is_total_variance: bool = True
    expiry_grid: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    expiry_medians: np.ndarray = field(
        default_factory=lambda: np.array([], dtype=float)
    )
    global_median: float = np.nan
    fit_diagnostics: dict[str, Any] = field(default_factory=dict)

    def fit(self, df: pd.DataFrame) -> "FairVolSurface":
        warnings: list[str] = []
        diagnostics = {
            "num_input_rows": int(len(df)),
            "num_surface_rows": 0,
            "num_fit_rows": 0,
            "fit_method": "uninitialized",
            "fit_success": False,
            "warnings": warnings,
        }

        if df.empty:
            warnings.append("No rows available for fitting.")
            diagnostics["fit_method"] = "empty"
            self.fit_diagnostics = diagnostics
            return self

        surface_mask = (
            df["surface_eligible"].fillna(False)
            if "surface_eligible" in df.columns
            else pd.Series(False, index=df.index)
        )
        fit_rows = df[surface_mask].copy()
        diagnostics["num_surface_rows"] = int(len(fit_rows))
        pre_otm_rows = fit_rows.copy()
        if self.config.use_otm_only_for_surface and not fit_rows.empty:
            otm_mask = (
                (fit_rows["option_type"] == "call")
                & (fit_rows["strike"] >= fit_rows["forward"])
            ) | (
                (fit_rows["option_type"] == "put")
                & (fit_rows["strike"] <= fit_rows["forward"])
            )
            fit_rows = fit_rows[otm_mask].copy()
            if fit_rows.empty and not pre_otm_rows.empty:
                warnings.append(
                    "OTM-only filter removed all rows; falling back to all surface-eligible rows."
                )
                fit_rows = pre_otm_rows

        target_col = (
            "total_variance" if self.config.use_total_variance_fit else "market_iv"
        )
        fit_rows = fit_rows[
            fit_rows["log_moneyness"].notna()
            & fit_rows["T"].notna()
            & fit_rows[target_col].notna()
            & np.isfinite(fit_rows["log_moneyness"])
            & np.isfinite(fit_rows["T"])
            & np.isfinite(fit_rows[target_col])
        ].copy()
        diagnostics["num_fit_rows"] = int(len(fit_rows))

        self.target_is_total_variance = self.config.use_total_variance_fit
        self._prepare_fallbacks(fit_rows if not fit_rows.empty else df, target_col)

        if len(fit_rows) < self.config.surface_min_points:
            warnings.append(
                f"Insufficient fit rows for preferred surface: {len(fit_rows)} < {self.config.surface_min_points}."
            )

        if fit_rows.empty:
            diagnostics["fit_method"] = "median_fallback"
            self.fit_diagnostics = diagnostics
            return self

        points = fit_rows[["log_moneyness", "T"]].to_numpy(dtype=float)
        values = fit_rows[target_col].to_numpy(dtype=float)
        unique_points, unique_idx = np.unique(points, axis=0, return_index=True)
        unique_values = values[unique_idx]

        try:
            if len(unique_points) >= 3:
                self.linear_model = LinearNDInterpolator(
                    unique_points, unique_values, fill_value=np.nan
                )
        except Exception as exc:
            warnings.append(f"Linear interpolation failed: {exc}")
            self.linear_model = None

        try:
            if len(unique_points) >= 1:
                self.nearest_model = NearestNDInterpolator(unique_points, unique_values)
        except Exception as exc:
            warnings.append(f"Nearest-neighbor fallback failed: {exc}")
            self.nearest_model = None

        if self.linear_model is not None:
            diagnostics["fit_method"] = "linear_nd_with_nearest_fallback"
        elif self.nearest_model is not None:
            diagnostics["fit_method"] = "nearest_only"
        else:
            diagnostics["fit_method"] = "median_fallback"

        diagnostics["fit_success"] = self.nearest_model is not None and len(
            fit_rows
        ) >= max(3, self.config.surface_min_points)
        self.fit_diagnostics = diagnostics
        return self

    def _prepare_fallbacks(self, df: pd.DataFrame, target_col: str) -> None:
        grouped = (
            df[["T", target_col]]
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
            .groupby("T", as_index=False)[target_col]
            .median()
            .sort_values("T")
        )
        self.expiry_grid = (
            grouped["T"].to_numpy(dtype=float)
            if not grouped.empty
            else np.array([], dtype=float)
        )
        self.expiry_medians = (
            grouped[target_col].to_numpy(dtype=float)
            if not grouped.empty
            else np.array([], dtype=float)
        )
        valid_target = df[target_col].replace([np.inf, -np.inf], np.nan).dropna()
        self.global_median = (
            float(valid_target.median()) if not valid_target.empty else np.nan
        )

    def _predict_target(self, log_moneyness, T) -> np.ndarray:
        k_values = np.asarray(log_moneyness, dtype=float)
        t_values = np.asarray(T, dtype=float)
        target_shape = np.broadcast_shapes(k_values.shape, t_values.shape)
        k_broadcast = np.broadcast_to(k_values, target_shape).astype(float)
        t_broadcast = np.broadcast_to(t_values, target_shape).astype(float)
        flat_points = np.column_stack([k_broadcast.ravel(), t_broadcast.ravel()])
        predictions = np.full(flat_points.shape[0], np.nan, dtype=float)

        if self.linear_model is not None:
            try:
                predictions = np.asarray(
                    self.linear_model(flat_points), dtype=float
                ).reshape(-1)
            except Exception:
                predictions = np.full(flat_points.shape[0], np.nan, dtype=float)

        missing = ~np.isfinite(predictions)
        if missing.any() and self.nearest_model is not None:
            try:
                predictions[missing] = np.asarray(
                    self.nearest_model(flat_points[missing]), dtype=float
                ).reshape(-1)
            except Exception:
                pass

        missing = ~np.isfinite(predictions)
        if missing.any():
            predictions[missing] = self._predict_from_expiry_medians(
                t_broadcast.ravel()[missing]
            )

        return predictions.reshape(target_shape)

    def _predict_from_expiry_medians(self, t_values: np.ndarray) -> np.ndarray:
        if self.expiry_grid.size == 0:
            return np.full_like(t_values, self.global_median, dtype=float)
        indices = np.abs(self.expiry_grid[:, None] - t_values[None, :]).argmin(axis=0)
        return self.expiry_medians[indices]

    def predict_total_variance(self, log_moneyness, T) -> np.ndarray:
        t_values = np.asarray(T, dtype=float)
        if self.target_is_total_variance:
            predicted = self._predict_target(log_moneyness, T)
            return np.maximum(predicted, 1e-10)
        predicted_iv = self._predict_target(log_moneyness, T)
        variance = np.square(np.maximum(predicted_iv, self.config.min_iv)) * np.maximum(
            t_values, 1e-8
        )
        return np.maximum(variance, 1e-10)

    def predict_iv(self, log_moneyness, T) -> np.ndarray:
        t_values = np.asarray(T, dtype=float)
        if self.target_is_total_variance:
            variance = self.predict_total_variance(log_moneyness, T)
            with np.errstate(divide="ignore", invalid="ignore"):
                predicted_iv = np.sqrt(
                    np.maximum(variance, 0.0) / np.maximum(t_values, 1e-8)
                )
        else:
            predicted_iv = self._predict_target(log_moneyness, T)
        predicted_iv = np.asarray(predicted_iv, dtype=float)
        predicted_iv = np.where(
            np.isfinite(predicted_iv),
            np.clip(predicted_iv, self.config.min_iv, self.config.max_iv),
            np.nan,
        )
        return predicted_iv
