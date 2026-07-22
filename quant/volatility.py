"""Volatility estimation and forecasting.

Why three families of estimators
--------------------------------
1. EWMA (RiskMetrics, lambda=0.94): the industry-standard reactive baseline.
   Robust, no fitting, responds quickly to shocks.
2. Range-based estimators (Parkinson, Garman-Klass, Yang-Zhang): use the full
   OHLC bar, not just close-to-close. Yang-Zhang is drift-independent and
   handles overnight gaps; it is roughly 7x more statistically efficient than
   close-to-close, which matters a lot with only ~1250 daily observations.
3. GARCH(1,1) fitted by maximum likelihood: the only one of the three that
   produces a genuine *forecast* — it models volatility clustering and mean
   reversion of variance toward a long-run level, so the h-day-ahead vol is
   not just "today's vol extrapolated".

The final forecast is a blend (50% GARCH, 30% EWMA, 20% Yang-Zhang).
Blending is deliberate: single-model vol forecasts are fragile, and a simple
convex combination of structurally different estimators is the standard
practitioner defence against model risk.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize

TRADING_DAYS = 252


def log_returns(close: pd.Series) -> pd.Series:
    return np.log(close / close.shift(1)).dropna()


# ----------------------------------------------------------------- EWMA ----

def ewma_vol_series(returns: pd.Series, lam: float = 0.94) -> pd.Series:
    """Daily EWMA volatility series (RiskMetrics lambda=0.94)."""
    r2 = returns.to_numpy() ** 2
    sig2 = np.empty_like(r2)
    sig2[0] = r2[: min(30, len(r2))].mean()
    for t in range(1, len(r2)):
        sig2[t] = lam * sig2[t - 1] + (1.0 - lam) * r2[t - 1]
    return pd.Series(np.sqrt(sig2), index=returns.index)


def ewma_vol_annual(returns: pd.Series, lam: float = 0.94) -> float:
    return float(ewma_vol_series(returns, lam).iloc[-1] * np.sqrt(TRADING_DAYS))


# ----------------------------------------------------- range estimators ----

def parkinson_vol(df: pd.DataFrame, window: int = 126) -> float:
    hl = np.log(df["High"] / df["Low"]).tail(window)
    return float(np.sqrt((hl**2).mean() / (4.0 * np.log(2.0)) * TRADING_DAYS))


def garman_klass_vol(df: pd.DataFrame, window: int = 126) -> float:
    d = df.tail(window)
    hl = np.log(d["High"] / d["Low"])
    co = np.log(d["Close"] / d["Open"])
    var = 0.5 * hl**2 - (2.0 * np.log(2.0) - 1.0) * co**2
    return float(np.sqrt(max(var.mean(), 0.0) * TRADING_DAYS))


def yang_zhang_vol(df: pd.DataFrame, window: int = 126) -> float:
    """Yang-Zhang (2000): drift-independent, handles overnight gaps."""
    d = df.tail(window + 1)
    o = np.log(d["Open"] / d["Close"].shift(1)).dropna()   # overnight
    c = np.log(d["Close"] / d["Open"]).iloc[1:]            # open-to-close
    h, l, cl, op = (np.log(d[x]).iloc[1:] for x in ["High", "Low", "Close", "Open"])
    rs = (h - cl) * (h - op) + (l - cl) * (l - op)          # Rogers-Satchell
    n = len(c)
    if n < 20:
        return float("nan")
    k = 0.34 / (1.34 + (n + 1) / (n - 1))
    var = o.var() + k * c.var() + (1.0 - k) * rs.mean()
    return float(np.sqrt(max(var, 0.0) * TRADING_DAYS))


def overnight_variance_share(df: pd.DataFrame, window: int = 126) -> float:
    """Fraction of daily variance realized in the overnight gap (close->open).

    Used by the Monte Carlo's Brownian-bridge barrier correction: a bridge
    assumes a continuous path between observations, but the overnight portion
    of a daily bar is a discrete jump you cannot get filled inside. Only the
    intraday share of variance should count toward touch probability."""
    d = df.tail(window + 1)
    o = np.log(d["Open"] / d["Close"].shift(1)).dropna()
    total = np.log(d["Close"] / d["Close"].shift(1)).dropna()
    if len(o) < 30 or total.var() <= 0:
        return 0.25  # sensible equity default
    share = float(o.var() / total.var())
    return float(np.clip(share, 0.05, 0.60))


# ---------------------------------------------------------------- GARCH ----

@dataclass
class GarchResult:
    omega: float
    alpha: float
    beta: float
    long_run_vol_annual: float   # sqrt of unconditional variance, annualized
    current_vol_annual: float    # conditional vol for the next day, annualized
    converged: bool
    sigma2_path: np.ndarray = field(repr=False)  # daily conditional variance (decimal^2)

    @property
    def persistence(self) -> float:
        return self.alpha + self.beta


def fit_garch11(returns: pd.Series) -> GarchResult | None:
    """GARCH(1,1) by MLE. Returns None if the sample is too short or the
    optimizer fails — callers must fall back to EWMA."""
    r = returns.dropna().to_numpy() * 100.0  # percent units for stability
    n = r.size
    if n < 250:
        return None
    var0 = float(r.var())

    def nll(params: np.ndarray) -> float:
        omega, alpha, beta = params
        if omega <= 1e-8 or alpha < 0 or beta < 0 or alpha + beta >= 0.999:
            return 1e10
        sig2 = np.empty(n)
        sig2[0] = var0
        for t in range(1, n):
            sig2[t] = omega + alpha * r[t - 1] ** 2 + beta * sig2[t - 1]
        sig2 = np.maximum(sig2, 1e-12)
        return float(0.5 * np.sum(np.log(sig2) + r**2 / sig2))

    x0 = np.array([0.05 * var0, 0.08, 0.88])
    try:
        res = minimize(nll, x0, method="Nelder-Mead",
                       options={"maxiter": 2000, "xatol": 1e-6, "fatol": 1e-6})
    except Exception:
        return None
    omega, alpha, beta = res.x
    if not res.success or omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 0.999:
        return None

    sig2 = np.empty(n)
    sig2[0] = var0
    for t in range(1, n):
        sig2[t] = omega + alpha * r[t - 1] ** 2 + beta * sig2[t - 1]
    next_var = omega + alpha * r[-1] ** 2 + beta * sig2[-1]
    lr_var = omega / (1.0 - alpha - beta)

    to_annual = lambda v_pct2: float(np.sqrt(max(v_pct2, 0.0)) / 100.0 * np.sqrt(TRADING_DAYS))
    return GarchResult(
        omega=float(omega), alpha=float(alpha), beta=float(beta),
        long_run_vol_annual=to_annual(lr_var),
        current_vol_annual=to_annual(next_var),
        converged=True,
        sigma2_path=sig2 / 100.0**2,
    )


def garch_forecast_path(g: GarchResult, horizon: int) -> np.ndarray:
    """Daily annualized vol forecast for the next `horizon` days.
    Variance mean-reverts to the long-run level at rate (alpha+beta)^h."""
    lr = (g.long_run_vol_annual / np.sqrt(TRADING_DAYS)) ** 2
    v1 = (g.current_vol_annual / np.sqrt(TRADING_DAYS)) ** 2
    p = g.persistence
    daily_var = lr + (p ** np.arange(horizon)) * (v1 - lr)
    return np.sqrt(daily_var) * np.sqrt(TRADING_DAYS)


# ---------------------------------------------------------------- blend ----

@dataclass
class VolForecast:
    annual: float                 # blended annualized vol used everywhere downstream
    horizon_avg_annual: float     # avg over the trade horizon (GARCH-shaped if available)
    components: dict[str, float]  # each estimator's annualized reading
    garch: GarchResult | None


def forecast_vol(df: pd.DataFrame, returns: pd.Series, horizon: int) -> VolForecast:
    ewma = ewma_vol_annual(returns)
    yz = yang_zhang_vol(df)
    if not np.isfinite(yz):
        yz = ewma
    g = fit_garch11(returns)

    if g is not None:
        path = garch_forecast_path(g, max(horizon, 1))
        garch_now = g.current_vol_annual
        garch_h = float(np.sqrt((path**2).mean()))
        blended = 0.5 * garch_now + 0.3 * ewma + 0.2 * yz
        horizon_avg = 0.5 * garch_h + 0.3 * ewma + 0.2 * yz
    else:
        blended = 0.6 * ewma + 0.4 * yz
        horizon_avg = blended

    return VolForecast(
        annual=float(blended),
        horizon_avg_annual=float(horizon_avg),
        components={
            "ewma": round(ewma, 4),
            "yang_zhang": round(yz, 4),
            "parkinson": round(parkinson_vol(df), 4),
            "garman_klass": round(garman_klass_vol(df), 4),
            "garch": round(g.current_vol_annual, 4) if g else float("nan"),
        },
        garch=g,
    )
