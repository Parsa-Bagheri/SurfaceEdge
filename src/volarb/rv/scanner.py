from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd

from volarb.config import ScannerConfig
from volarb.data.cleaner import clean_option_chain
from volarb.data.fetcher import fetch_option_chain
from volarb.data.schemas import ScanResult
from volarb.pricing.greeks import add_greeks
from volarb.rv.liquidity import apply_liquidity_filters
from volarb.rv.residuals import compute_residuals
from volarb.rv.scoring import score_candidates
from volarb.rv.trade_builder import build_trade_ideas
from volarb.surface.coordinates import add_surface_coordinates
from volarb.surface.fitter import FairVolSurface


class SurfaceRVScanner:
    def __init__(self, config: ScannerConfig):
        self.config = config

    def scan(self, ticker: str) -> ScanResult:
        try:
            raw_chain = fetch_option_chain(ticker)
            cleaned = clean_option_chain(raw_chain, self.config)
            coordinated = add_surface_coordinates(cleaned, self.config)
            greeked = add_greeks(coordinated, self.config)
            greeked["surface_eligible"] = (
                greeked["surface_eligible"].fillna(False)
                & greeked["log_moneyness"].notna()
                & greeked["T"].notna()
            )

            surface = FairVolSurface(self.config).fit(greeked)
            residuals = compute_residuals(greeked, surface, self.config)
            liquid = apply_liquidity_filters(residuals, self.config)
            scored = score_candidates(liquid, self.config)
            candidates = (
                scored[scored["candidate_flag"].fillna(False)]
                .copy()
                .reset_index(drop=True)
            )
            trade_ideas = build_trade_ideas(candidates, scored, self.config)
            diagnostics = self._build_diagnostics(
                scored, candidates, trade_ideas, surface.fit_diagnostics
            )

            quote_date = None
            if not scored.empty and scored["quote_date"].notna().any():
                quote_date = str(
                    pd.to_datetime(scored["quote_date"].iloc[0]).isoformat()
                )
            spot = float(scored["spot"].iloc[0]) if not scored.empty else None
            return ScanResult(
                ticker=ticker.upper(),
                spot=spot,
                quote_date=quote_date,
                config=self.config,
                surface_diagnostics=surface.fit_diagnostics,
                full_chain=scored,
                candidates=candidates,
                trade_ideas=trade_ideas,
                diagnostics_summary=diagnostics,
            )
        except Exception as exc:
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
                "warnings": [str(exc)],
            }
            return ScanResult(
                ticker=ticker.upper(),
                spot=None,
                quote_date=None,
                config=self.config,
                surface_diagnostics={"fit_success": False, "warnings": [str(exc)]},
                full_chain=pd.DataFrame(),
                candidates=pd.DataFrame(),
                trade_ideas=pd.DataFrame(),
                diagnostics_summary=diagnostics,
                error=str(exc),
            )

    def _build_diagnostics(
        self,
        full_chain: pd.DataFrame,
        candidates: pd.DataFrame,
        trade_ideas: pd.DataFrame,
        surface_diagnostics: dict,
    ) -> dict[str, object]:
        warnings = list(surface_diagnostics.get("warnings", []))
        if candidates.empty:
            warnings.append("No candidates passed all thresholds.")

        return {
            "rows_loaded": int(len(full_chain)),
            "rows_valid_bid_ask": int(
                full_chain.get("valid_bid_ask", pd.Series(dtype=bool))
                .fillna(False)
                .sum()
            ),
            "rows_surface_eligible": int(
                full_chain.get("surface_eligible", pd.Series(dtype=bool))
                .fillna(False)
                .sum()
            ),
            "rows_liquidity_pass": int(
                full_chain.get("liquidity_pass", pd.Series(dtype=bool))
                .fillna(False)
                .sum()
            ),
            "candidates_count": int(len(candidates)),
            "trade_ideas_count": int(len(trade_ideas)),
            "median_spread": float(full_chain["spread"].median())
            if not full_chain.empty
            else np.nan,
            "median_iv": float(full_chain["market_iv"].median())
            if not full_chain.empty
            else np.nan,
            "surface_fit_success": bool(surface_diagnostics.get("fit_success", False)),
            "warnings": warnings,
            "config": asdict(self.config),
        }
