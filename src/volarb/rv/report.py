from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from volarb.data.schemas import ScanResult


def _json_default(value: Any):
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.generic):
        return value.item()
    if pd.isna(value):
        return None
    return str(value)


def _frame_for_export(df: pd.DataFrame) -> pd.DataFrame:
    export_df = df.copy()
    for column in export_df.columns:
        if pd.api.types.is_datetime64_any_dtype(export_df[column]):
            export_df[column] = export_df[column].astype(str)
    return export_df.replace([np.inf, -np.inf], np.nan)


def summarize_scan(result: ScanResult) -> str:
    if result.error:
        return f"Scan failed for {result.ticker}: {result.error}"
    diagnostics = result.diagnostics_summary
    return (
        f"{result.ticker} spot={result.spot:.2f} rows={diagnostics['rows_loaded']} "
        f"surface_rows={diagnostics['rows_surface_eligible']} candidates={diagnostics['candidates_count']} "
        f"trades={diagnostics['trade_ideas_count']} surface_ok={diagnostics['surface_fit_success']}"
    )


def export_candidates_csv(result: ScanResult, path) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _frame_for_export(result.candidates).to_csv(output_path, index=False)
    return output_path


def export_candidates_json(result: ScanResult, path) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(
            _frame_for_export(result.candidates).to_dict(orient="records"),
            handle,
            indent=2,
            default=_json_default,
        )
    return output_path


def export_trade_ideas_csv(result: ScanResult, path) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _frame_for_export(result.trade_ideas).to_csv(output_path, index=False)
    return output_path


def export_trade_ideas_json(result: ScanResult, path) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(
            _frame_for_export(result.trade_ideas).to_dict(orient="records"),
            handle,
            indent=2,
            default=_json_default,
        )
    return output_path


def export_diagnostics_json(result: ScanResult, path) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "ticker": result.ticker,
        "spot": result.spot,
        "quote_date": result.quote_date,
        "surface_diagnostics": result.surface_diagnostics,
        "diagnostics_summary": result.diagnostics_summary,
        "error": result.error,
    }
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=_json_default)
    return output_path
