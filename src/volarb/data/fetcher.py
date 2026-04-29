from __future__ import annotations

import math

import pandas as pd
import yfinance as yf


REQUIRED_COLUMNS = [
    "ticker",
    "quote_date",
    "expiration",
    "dte",
    "option_type",
    "strike",
    "bid",
    "ask",
    "last",
    "volume",
    "open_interest",
    "market_iv",
    "contract_symbol",
    "spot",
]


def _extract_spot(ticker: yf.Ticker) -> float:
    fast_info = getattr(ticker, "fast_info", None)
    if fast_info is not None:
        for key in ("lastPrice", "last_price", "regularMarketPrice", "previousClose"):
            value = fast_info.get(key) if hasattr(fast_info, "get") else None
            if value is not None and math.isfinite(float(value)) and float(value) > 0:
                return float(value)

    history = ticker.history(period="5d", interval="1d", auto_adjust=False)
    if not history.empty:
        close = history["Close"].dropna()
        if (
            not close.empty
            and math.isfinite(float(close.iloc[-1]))
            and float(close.iloc[-1]) > 0
        ):
            return float(close.iloc[-1])

    info = getattr(ticker, "info", None) or {}
    for key in ("currentPrice", "regularMarketPrice", "previousClose"):
        value = info.get(key)
        if value is not None and math.isfinite(float(value)) and float(value) > 0:
            return float(value)

    raise RuntimeError("Unable to determine current spot price from yfinance.")


def fetch_option_chain(ticker: str) -> pd.DataFrame:
    symbol = ticker.upper().strip()
    if not symbol:
        raise ValueError("Ticker symbol is required.")

    yf_ticker = yf.Ticker(symbol)
    spot = _extract_spot(yf_ticker)
    expirations = list(yf_ticker.options or [])
    if not expirations:
        raise RuntimeError(f"No listed option expirations returned for {symbol}.")

    quote_date = pd.Timestamp.now(tz="UTC").tz_localize(None)
    frames: list[pd.DataFrame] = []

    for expiration in expirations:
        expiration_ts = pd.Timestamp(expiration).tz_localize(None)
        dte = max((expiration_ts.normalize() - quote_date.normalize()).days, 0)
        chain = yf_ticker.option_chain(expiration)

        for option_type, table in (("call", chain.calls), ("put", chain.puts)):
            if table is None or table.empty:
                continue

            normalized = pd.DataFrame(
                {
                    "ticker": symbol,
                    "quote_date": quote_date,
                    "expiration": expiration_ts.normalize(),
                    "dte": dte,
                    "option_type": option_type,
                    "strike": pd.to_numeric(table.get("strike"), errors="coerce"),
                    "bid": pd.to_numeric(table.get("bid"), errors="coerce"),
                    "ask": pd.to_numeric(table.get("ask"), errors="coerce"),
                    "last": pd.to_numeric(table.get("lastPrice"), errors="coerce"),
                    "volume": pd.to_numeric(table.get("volume"), errors="coerce"),
                    "open_interest": pd.to_numeric(
                        table.get("openInterest"), errors="coerce"
                    ),
                    "market_iv": pd.to_numeric(
                        table.get("impliedVolatility"), errors="coerce"
                    ),
                    "contract_symbol": table.get("contractSymbol"),
                    "spot": spot,
                }
            )
            frames.append(normalized[REQUIRED_COLUMNS])

    if not frames:
        raise RuntimeError(f"No option rows returned for {symbol}.")

    chain_df = pd.concat(frames, ignore_index=True)
    chain_df["option_type"] = (
        chain_df["option_type"]
        .astype(str)
        .str.lower()
        .replace({"calls": "call", "puts": "put"})
    )
    chain_df["expiration"] = pd.to_datetime(chain_df["expiration"]).dt.tz_localize(None)
    chain_df["quote_date"] = pd.to_datetime(chain_df["quote_date"]).dt.tz_localize(None)
    return chain_df
