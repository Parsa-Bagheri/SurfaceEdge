from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from volarb.config import ScannerConfig


@dataclass
class ScanResult:
    ticker: str
    spot: float | None
    quote_date: str | None
    config: ScannerConfig
    surface_diagnostics: dict[str, Any] = field(default_factory=dict)
    full_chain: pd.DataFrame = field(default_factory=pd.DataFrame)
    candidates: pd.DataFrame = field(default_factory=pd.DataFrame)
    trade_ideas: pd.DataFrame = field(default_factory=pd.DataFrame)
    diagnostics_summary: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    @property
    def success(self) -> bool:
        return self.error is None
