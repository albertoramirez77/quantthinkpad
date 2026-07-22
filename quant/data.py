"""Market data layer — free data via yfinance.

Design notes
------------
- Daily bars, auto-adjusted for splits/dividends (total-return prices), which is
  what every downstream estimator assumes.
- Hard validation up front: every estimator in this package silently degrades
  if it's fed gappy or too-short history, so we fail loudly here instead.
"""

from __future__ import annotations

import time
from functools import lru_cache

import pandas as pd
import yfinance as yf

MIN_ROWS = 300  # ~14 months of trading days; GARCH and Hurst need this much
REQUIRED_COLS = ["Open", "High", "Low", "Close", "Volume"]


class DataError(Exception):
    """Raised when a ticker can't be fetched or has unusable history."""


def fetch_history(ticker: str, period: str = "5y") -> pd.DataFrame:
    """Fetch daily OHLCV for a ticker. Raises DataError on any problem."""
    ticker = ticker.strip().upper()
    if not ticker or not all(c.isalnum() or c in ".-^=" for c in ticker):
        raise DataError(f"'{ticker}' is not a valid ticker symbol")

    # Yahoo rate-limits bursts; one spaced retry rescues the marginal cases.
    last_exc: Exception | None = None
    df = None
    for attempt in range(2):
        try:
            df = yf.Ticker(ticker).history(period=period, auto_adjust=True)
            last_exc = None
            break
        except Exception as exc:  # yfinance raises a grab-bag of exception types
            last_exc = exc
            if attempt == 0 and "Too Many Requests" in str(exc):
                time.sleep(12.0)
                continue
            break
    if last_exc is not None:
        raise DataError(f"Failed to download {ticker}: {last_exc}") from last_exc

    if df is None or df.empty:
        raise DataError(f"No data returned for {ticker} — check the symbol")

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise DataError(f"{ticker}: missing columns {missing}")

    df = df[REQUIRED_COLS].copy()
    df = df[df["Close"] > 0].dropna(subset=["Open", "High", "Low", "Close"])
    df["Volume"] = df["Volume"].fillna(0.0)

    if len(df) < MIN_ROWS:
        raise DataError(
            f"{ticker}: only {len(df)} usable daily bars — need at least "
            f"{MIN_ROWS} for the statistical models to be meaningful"
        )
    return df


@lru_cache(maxsize=4)
def _fetch_benchmark_cached(period: str) -> pd.DataFrame | None:
    try:
        return fetch_history("SPY", period=period)
    except DataError:
        return None


def fetch_benchmark(period: str = "5y") -> pd.DataFrame | None:
    """SPY history for beta/correlation. Returns None instead of raising —
    a missing benchmark should degrade the report, not kill it.

    Cached for the process lifetime: analyzing N tickers must not download
    SPY N times (that is exactly what trips yfinance's rate limiter)."""
    df = _fetch_benchmark_cached(period)
    # Return a copy so callers can't mutate the cached frame.
    return df.copy() if df is not None else None
