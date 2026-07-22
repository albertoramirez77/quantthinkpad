"""Options-implied volatility vs the model's forecast.

Why this is the highest information-per-request signal available for free
--------------------------------------------------------------------------
The options market publishes its own volatility forecast all day long. My
GARCH/EWMA/Yang-Zhang blend only knows the past; implied vol embeds what
option traders know about the *future* — scheduled events, pending news,
positioning. The comparison is a two-sided diagnostic:

- IV far ABOVE the model  -> the market is pricing risk the historical data
  can't see. Do not trust mean-reversion levels blindly; find out what the
  event is (usually earnings — cross-check the events module).
- IV far BELOW the model  -> either complacency, or the model's trailing
  window is contaminated by a vol spike that option traders consider over.
- The gap itself is (a crude read on) the variance risk premium.

Implementation notes: nearest expiry to ~30 DTE; ATM IV taken as the average
of the closest-to-spot call and put IVs (poor-man's straddle vol), requiring
a sane quote (IV in (1%, 400%), nonzero bid or lastPrice). yfinance option
data is retail-grade — treat this as a signal flag, not a pricing input.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yfinance as yf


@dataclass
class IVIntel:
    expiry: str
    dte: int                 # calendar days to expiry
    atm_iv: float            # annualized, decimal
    model_vol: float         # the dashboard's blended forecast, annualized
    gap: float               # atm_iv - model_vol (decimal vol points)
    interpretation: str


def _nearest_atm_iv(chain_df: pd.DataFrame, spot: float) -> float | None:
    d = chain_df.copy()
    d = d[np.isfinite(d["impliedVolatility"])]
    d = d[(d["impliedVolatility"] > 0.01) & (d["impliedVolatility"] < 4.0)]
    live = (d.get("bid", 0.0).fillna(0.0) > 0) | (d.get("lastPrice", 0.0).fillna(0.0) > 0)
    d = d[live]
    if d.empty:
        return None
    d = d.iloc[(d["strike"] - spot).abs().argsort()[:2]]
    return float(d["impliedVolatility"].mean())


def fetch_iv_intel(
    ticker: str,
    spot: float,
    model_vol_annual: float,
    target_dte: int = 30,
) -> IVIntel | None:
    """Best-effort ATM implied vol near 30 DTE. None on any failure —
    options data must never break the core analysis."""
    try:
        tk = yf.Ticker(ticker)
        expiries = tk.options
        if not expiries:
            return None
        today = datetime.now(timezone.utc).date()
        scored = []
        for e in expiries:
            try:
                dte = (datetime.strptime(e, "%Y-%m-%d").date() - today).days
            except ValueError:
                continue
            if dte >= 7:  # sub-weekly options are gamma noise, skip
                scored.append((abs(dte - target_dte), dte, e))
        if not scored:
            return None
        _, dte, expiry = min(scored)

        chain = tk.option_chain(expiry)
        ivs = [iv for iv in (_nearest_atm_iv(chain.calls, spot),
                             _nearest_atm_iv(chain.puts, spot)) if iv is not None]
        if not ivs:
            return None
        atm_iv = float(np.mean(ivs))
    except Exception:
        return None

    gap = atm_iv - model_vol_annual
    if gap > 0.08:
        interp = (
            f"Options are pricing {100*gap:+.0f} vol points more risk than the "
            "historical models see. The market expects something the price "
            "history doesn't show — check the earnings date and recent news "
            "before trusting mean-reversion levels."
        )
    elif gap < -0.05:
        interp = (
            f"Options are pricing {100*gap:+.0f} vol points LESS risk than the "
            "model. Either the market considers the recent turbulence over, or "
            "it's complacent — insurance (puts) is cheap by the model's math."
        )
    else:
        interp = (
            "Options and the model roughly agree on forward volatility — no "
            "hidden-event signal in the vol surface."
        )

    return IVIntel(
        expiry=expiry, dte=dte, atm_iv=round(atm_iv, 4),
        model_vol=round(model_vol_annual, 4), gap=round(gap, 4),
        interpretation=interp,
    )
