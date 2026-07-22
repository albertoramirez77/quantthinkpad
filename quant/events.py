"""Earnings-event awareness.

Why this module exists
----------------------
The Monte Carlo resamples ordinary trading days, so it structurally cannot
see *scheduled* jumps — and earnings are exactly that. A buy zone that looks
statistically safe can sit three days before a print that routinely moves the
stock 8%. Two responses, both implemented here:

1. Surface it: next earnings date, whether it falls inside the trade horizon,
   and the stock's own historical earnings-day move distribution (its jump
   signature, measured, not assumed).
2. Respect it: when earnings fall inside the horizon, the engine halves the
   position size. Half-sizing through binary events is a standard desk rule —
   the information edge on the event is zero, so the position taken into it
   should be one you'd be comfortable seeing gapped against you.

Everything degrades gracefully: ETFs/indices have no earnings, and yfinance's
calendar endpoints are flaky — a None here must never break the analysis.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import yfinance as yf


@dataclass
class EarningsIntel:
    next_date: str | None          # ISO date of the next scheduled print
    trading_days_until: int | None
    within_horizon: bool
    n_past_events: int
    avg_abs_move: float | None     # mean |close-to-close| return on past prints
    worst_move: float | None       # most negative earnings-day return
    past_moves: list[float] = field(default_factory=list)


def earnings_intel(
    ticker: str,
    history: pd.DataFrame,
    horizon_trading_days: int,
) -> EarningsIntel | None:
    """Best-effort earnings intelligence. Returns None when unavailable
    (ETFs, indices, network trouble) — callers must treat None as 'unknown',
    not 'no earnings risk'."""
    try:
        ed = yf.Ticker(ticker).earnings_dates
    except Exception:
        return None
    if ed is None or len(ed) == 0:
        return None

    try:
        dates = pd.to_datetime(ed.index)
        tz = history.index.tz
        if dates.tz is None:
            dates = dates.tz_localize(tz)
        else:
            dates = dates.tz_convert(tz)
        now = history.index[-1]

        future = sorted(d for d in dates if d > now)
        next_date = future[0] if future else None
        if next_date is not None:
            cal_days = (next_date - now).days
            tdays = max(int(round(cal_days * 5 / 7)), 0)
        else:
            tdays = None

        # Historical earnings-day moves: the return of the first trading
        # session at-or-after each past print (AMC prints move the next day;
        # matching to the following session covers both AMC and BMO within
        # one bar, which is the resolution daily data allows).
        rets = np.log(history["Close"] / history["Close"].shift(1))
        moves: list[float] = []
        for d in dates:
            if d >= now:
                continue
            pos = history.index.searchsorted(d)
            for offset in (0, 1):
                if 0 < pos + offset < len(history):
                    moves.append(float(rets.iloc[pos + offset]))
                    break
        moves = [m for m in moves if np.isfinite(m)]

        return EarningsIntel(
            next_date=str(next_date.date()) if next_date is not None else None,
            trading_days_until=tdays,
            within_horizon=(tdays is not None and tdays <= horizon_trading_days),
            n_past_events=len(moves),
            avg_abs_move=float(np.mean(np.abs(moves))) if moves else None,
            worst_move=float(np.min(moves)) if moves else None,
            past_moves=[round(m, 4) for m in moves],
        )
    except Exception:
        return None
