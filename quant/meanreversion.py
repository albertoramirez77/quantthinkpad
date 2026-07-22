"""Ornstein-Uhlenbeck / AR(1) mean-reversion model.

The idea
--------
Model the *residual* of log price around a slow anchor (50-day EMA of log
price) as an AR(1) process:

    x_t = phi * x_{t-1} + eps_t        (discrete-time OU)

- phi close to 1  -> deviations are persistent (little mean reversion)
- phi << 1        -> deviations decay fast

From phi we get the half-life of a deviation: HL = -ln(2)/ln(phi).
The stationary standard deviation sigma_x = sd(eps)/sqrt(1-phi^2) gives a
natural unit for "how stretched is price right now" — the z-score. Entry
bands at z = -0.75 / -1.5 are where mean-reversion entries historically make
sense: deep enough to have edge after costs, shallow enough to trigger.

We also run an Augmented Dickey-Fuller test on the residual. If ADF can't
reject a unit root (p > 0.1), the "mean" we're reverting to is statistically
dubious and downstream logic treats the z-score with less confidence.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller


@dataclass
class OUFit:
    phi: float
    half_life_days: float      # inf if phi >= 1 (no mean reversion)
    sigma_eq: float            # stationary sd of the residual (log units)
    zscore: float              # current residual / sigma_eq
    anchor_price: float        # exp(anchor log price), the "fair value" magnet
    adf_pvalue: float          # ADF test on residual; < 0.05 = solidly stationary
    residual: pd.Series        # log-price residual series (for plotting)
    anchor: pd.Series          # anchor price series (for plotting)


def fit_ou(close: pd.Series, anchor_span: int = 50, run_adf: bool = True) -> OUFit:
    log_p = np.log(close)
    anchor_log = log_p.ewm(span=anchor_span, adjust=False).mean()
    resid = (log_p - anchor_log).dropna()

    x = resid.to_numpy()
    x_lag, x_now = x[:-1], x[1:]
    denom = float(np.dot(x_lag, x_lag))
    phi = float(np.dot(x_lag, x_now) / denom) if denom > 1e-18 else 0.0
    phi = float(np.clip(phi, -0.999, 0.9999))

    eps = x_now - phi * x_lag
    sd_eps = float(eps.std())
    if 0.0 < phi < 1.0:
        half_life = float(-np.log(2.0) / np.log(phi))
        sigma_eq = sd_eps / np.sqrt(1.0 - phi**2) if sd_eps > 0 else float("nan")
    else:
        half_life = float("inf")
        sigma_eq = float(x.std())

    if not np.isfinite(sigma_eq) or sigma_eq <= 1e-8:
        sigma_eq = max(float(x.std()), 1e-6)

    z = float(x[-1] / sigma_eq)

    if run_adf:
        try:
            adf_p = float(adfuller(x, autolag="AIC")[1])
        except Exception:
            adf_p = 1.0
    else:
        # Backtester path: ADF is diagnostic-only and too slow to run
        # hundreds of times in a walk-forward loop.
        adf_p = float("nan")

    return OUFit(
        phi=phi,
        half_life_days=half_life,
        sigma_eq=sigma_eq,
        zscore=z,
        anchor_price=float(np.exp(anchor_log.iloc[-1])),
        adf_pvalue=adf_p,
        residual=resid,
        anchor=np.exp(anchor_log),
    )
