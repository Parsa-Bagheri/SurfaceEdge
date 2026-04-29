from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from flask import Flask, jsonify, render_template, request

from volarb.config import build_config
from volarb.data.schemas import ScanResult
from volarb.rv.scanner import SurfaceRVScanner


BASE_DIR = Path(__file__).resolve().parent


def create_app() -> Flask:
    app = Flask(
        __name__,
        template_folder=str(BASE_DIR / "templates"),
        static_folder=str(BASE_DIR / "static"),
    )

    @app.get("/")
    def index():
        return render_template(
            "index.html",
            form=_default_form(),
            result=None,
            summary=None,
            diagnostics=None,
            heatmap_html=None,
            candidates=[],
            trades=[],
            candidate_columns=[],
            trade_columns=[],
        )

    @app.post("/scan")
    def scan():
        form = _merged_form(request.form)
        result = _run_scan(form)
        return render_template(
            "index.html",
            form=form,
            result=result,
            summary=result.diagnostics_summary if result else None,
            diagnostics=result.diagnostics_summary if result else None,
            heatmap_html=_build_heatmap(result.full_chain)
            if result and result.success
            else None,
            candidates=_records(result.candidates if result else pd.DataFrame()),
            trades=_records(result.trade_ideas if result else pd.DataFrame()),
            candidate_columns=[
                "contract_symbol",
                "expiration",
                "dte",
                "option_type",
                "strike",
                "market_iv",
                "fair_iv",
                "iv_residual",
                "residual_z",
                "net_edge",
                "liquidity_score",
                "signal_score",
                "richness_direction",
            ],
            trade_columns=[
                "strategy_type",
                "expiration",
                "entry_mid",
                "max_profit",
                "max_loss",
                "net_edge",
                "confidence_bucket",
                "rationale_short",
            ],
        )

    def api_scan():
        form = _merged_form(request.args)
        result = _run_scan(form)
        payload = _json_safe(
            {
                "ticker": result.ticker,
                "spot": result.spot,
                "quote_date": result.quote_date,
                "summary": result.diagnostics_summary,
                "surface_diagnostics": result.surface_diagnostics,
                "candidates": _records(result.candidates),
                "trade_ideas": _records(result.trade_ideas),
                "error": result.error,
            }
        )
        return jsonify(payload), (200 if result.success else 400)

    app.add_url_rule("/api/scan", view_func=api_scan, methods=["GET"])

    return app


def _default_form() -> dict[str, str]:
    return {
        "ticker": "AAPL",
        "mode": "balanced",
        "dte_min": "",
        "dte_max": "",
        "min_open_interest": "",
        "max_proportional_spread": "",
        "min_abs_residual_z": "",
        "min_net_edge": "",
    }


def _merged_form(source) -> dict[str, str]:
    form = _default_form()
    for key in form:
        if key in source and source.get(key) is not None:
            form[key] = str(source.get(key))
    return form


def _normalize_optional_value(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.strip()
    return normalized if normalized not in {"", "None"} else None


def _parse_optional_int(value: str | None, field_name: str) -> int | None:
    normalized = _normalize_optional_value(value)
    if normalized is None:
        return None
    try:
        return int(normalized)
    except ValueError as exc:
        raise ValueError(
            f"Invalid value for {field_name}: expected an integer."
        ) from exc


def _parse_optional_float(value: str | None, field_name: str) -> float | None:
    normalized = _normalize_optional_value(value)
    if normalized is None:
        return None
    try:
        return float(normalized)
    except ValueError as exc:
        raise ValueError(f"Invalid value for {field_name}: expected a number.") from exc


def _error_result(form: dict[str, str], error: str) -> ScanResult:
    diagnostics = {
        "rows_loaded": 0,
        "rows_valid_bid_ask": 0,
        "rows_surface_eligible": 0,
        "rows_liquidity_pass": 0,
        "candidates_count": 0,
        "trade_ideas_count": 0,
        "median_spread": np.nan,
        "median_iv": np.nan,
        "surface_fit_success": False,
        "warnings": [error],
    }
    return ScanResult(
        ticker=form.get("ticker", "").upper(),
        spot=None,
        quote_date=None,
        config=build_config(),
        surface_diagnostics={"fit_success": False, "warnings": [error]},
        full_chain=pd.DataFrame(),
        candidates=pd.DataFrame(),
        trade_ideas=pd.DataFrame(),
        diagnostics_summary=diagnostics,
        error=error,
    )


def _run_scan(form: dict[str, str]):
    try:
        config = build_config(
            form.get("mode", "balanced"),
            dte_min=_parse_optional_int(form.get("dte_min"), "dte_min"),
            dte_max=_parse_optional_int(form.get("dte_max"), "dte_max"),
            min_open_interest=_parse_optional_int(
                form.get("min_open_interest"), "min_open_interest"
            ),
            max_proportional_spread=_parse_optional_float(
                form.get("max_proportional_spread"), "max_proportional_spread"
            ),
            min_abs_residual_z=_parse_optional_float(
                form.get("min_abs_residual_z"), "min_abs_residual_z"
            ),
            min_net_edge=_parse_optional_float(
                form.get("min_net_edge"), "min_net_edge"
            ),
        )
    except (AttributeError, TypeError, ValueError) as exc:
        return _error_result(form, str(exc))
    scanner = SurfaceRVScanner(config)
    return scanner.scan(form.get("ticker", ""))


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if pd.isna(value):
        return None
    return value


def _records(df: pd.DataFrame, limit: int = 200) -> list[dict]:
    if df is None or df.empty:
        return []
    export_df = df.head(limit).replace([np.inf, -np.inf], np.nan).copy()
    for column in export_df.columns:
        if pd.api.types.is_datetime64_any_dtype(export_df[column]):
            export_df[column] = export_df[column].astype(str)
    return export_df.where(pd.notna(export_df), None).to_dict(orient="records")


def _build_heatmap(full_chain: pd.DataFrame) -> str | None:
    if full_chain is None or full_chain.empty:
        return None
    heatmap_source = (
        full_chain[["strike", "dte", "residual_z"]]
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )
    if heatmap_source.empty:
        return None
    pivot = heatmap_source.pivot_table(
        index="dte", columns="strike", values="residual_z", aggfunc="mean"
    ).sort_index()
    if pivot.empty:
        return None
    figure = go.Figure(
        data=go.Heatmap(
            x=[float(column) for column in pivot.columns],
            y=[int(index) for index in pivot.index],
            z=pivot.to_numpy(),
            colorscale="RdBu",
            colorbar={"title": "Residual Z"},
        )
    )
    figure.update_layout(
        title="Residual Heatmap",
        xaxis_title="Strike",
        yaxis_title="DTE",
        template="plotly_white",
        margin={"l": 40, "r": 20, "t": 50, "b": 40},
        height=420,
    )
    return pio.to_html(figure, include_plotlyjs=False, full_html=False)


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
