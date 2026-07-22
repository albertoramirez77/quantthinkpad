"""Regime detection.

Why regime comes first
----------------------
The single most common failure of retail "buy/sell level" tools is applying
mean-reversion logic to a trending stock (catching falling knives) or trend
logic to a range-bound one (buying breakouts that immediately fade). Every
level and probability downstream of this module branches on the regime call,
so we triangulate it from three independent measurements:

1. Hurst exponent (variance-ratio scaling of log prices): H < 0.5 means
   increments anti-correlate (mean-reverting), H > 0.5 means they trend.
2. Trend filter: price vs 200d SMA, 50d vs 200d SMA, and the t-statistic of a
   63-day linear regression on log price. The t-stat matters — a slope alone
   says nothing about whether the trend is distinguishable from noise.
3. Volatility regime: current EWMA vol percentile vs its own 2-year history.
   High-vol regimes widen every band and downweight conviction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from .volatility import ewma_vol_series, TRADING_DAYS

TRENDING_UP = "TRENDING_UP"
TRENDING_DOWN = "TRENDING_DOWN"
MEAN_REVERTING = "MEAN_REVERTING"
RANDOM_WALK = "RANDOM_WALK"


@dataclass
class Regime:
    label: str
    hurst: float
    trend_tstat: float          # t-stat of 63d log-price regression slope
    trend_slope_daily: float    # daily log-price drift from that regression
    price_vs_sma200: float      # price / SMA200 - 1
    sma50_vs_sma200: float      # SMA50 / SMA200 - 1
    vol_percentile: float       # current EWMA vol vs 2y history, 0..1
    description: str


def hurst_exponent(log_close: pd.Series, max_lag: int = 20) -> float:
    """Variance-scaling Hurst estimate on the last ~2y of log prices.

    std(p_t - p_{t-tau}) ~ tau^H  =>  H is the slope of log(std) vs log(tau).
    """
    p = log_close.to_numpy()[-504:]
    lags = np.arange(2, max_lag + 1)
    tau = []
    for lag in lags:
        diff = p[lag:] - p[:-lag]
        s = diff.std()
        tau.append(s if s > 0 else np.nan)
    tau = np.asarray(tau)
    mask = np.isfinite(tau) & (tau > 0)
    if mask.sum() < 5:
        return 0.5
    slope, _ = np.polyfit(np.log(lags[mask]), np.log(tau[mask]), 1)
    return float(np.clip(slope, 0.0, 1.0))


def _trend_regression(log_close: pd.Series, window: int = 63) -> tuple[float, float]:
    """(daily slope, t-stat) of an OLS fit of log price on time."""
    y = log_close.to_numpy()[-window:]
    x = np.arange(len(y), dtype=float)
    res = stats.linregress(x, y)
    if res.stderr and res.stderr > 0:
        t = res.slope / res.stderr
    else:
        t = 0.0
    return float(res.slope), float(t)


def classify_regime(close: pd.Series, returns: pd.Series) -> Regime:
    log_close = np.log(close)
    h = hurst_exponent(log_close)
    slope, tstat = _trend_regression(log_close)

    sma50 = close.rolling(50).mean().iloc[-1]
    sma200 = close.rolling(200).mean().iloc[-1]
    price = close.iloc[-1]
    p200 = float(price / sma200 - 1.0)
    s5200 = float(sma50 / sma200 - 1.0)

    vol = ewma_vol_series(returns) * np.sqrt(TRADING_DAYS)
    hist = vol.tail(504)
    vol_pct = float((hist <= vol.iloc[-1]).mean())

    # Decision: structural trend filters lead, but a trend call additionally
    # requires Hurst >= 0.45. OLS t-stats assume iid errors and are badly
    # inflated on autocorrelated series — a strongly anti-persistent (H<0.45)
    # series can flash t>2 over 63 days and still snap back. Never trade a
    # statistically mean-reverting series as a trend.
    if p200 > 0 and s5200 > 0 and tstat > 2.0 and h >= 0.45:
        label = TRENDING_UP
        desc = ("Confirmed uptrend: price above the 200d average, 50d above "
                f"200d, and the 63d drift is statistically significant (t={tstat:.1f}).")
    elif p200 < 0 and s5200 < 0 and tstat < -2.0 and h >= 0.45:
        label = TRENDING_DOWN
        desc = ("Confirmed downtrend: price below the 200d average, 50d below "
                f"200d, and the 63d drift is significantly negative (t={tstat:.1f}).")
    elif h < 0.45:
        label = MEAN_REVERTING
        drift_note = ""
        if p200 > 0 and s5200 > 0:
            drift_note = (" The moving-average structure points up, but with this "
                          "much anti-persistence the right trade is buying dips "
                          "to the anchor, not chasing the drift.")
        elif p200 < 0 and s5200 < 0:
            drift_note = (" Note: the moving-average structure points down — "
                          "dislocations revert, but the anchor itself is drifting lower.")
        desc = (f"Hurst exponent {h:.2f} < 0.45: price increments anti-correlate, "
                "so deviations from the trend anchor tend to snap back." + drift_note)
    elif h > 0.58 and abs(tstat) > 1.0:
        label = TRENDING_UP if tstat > 0 else TRENDING_DOWN
        desc = (f"Hurst exponent {h:.2f} indicates persistence and the recent "
                f"drift points {'up' if tstat > 0 else 'down'} (t={tstat:.1f}), "
                "but the moving-average structure hasn't fully confirmed it.")
    else:
        label = RANDOM_WALK
        desc = (f"Hurst exponent {h:.2f} is near 0.5 and no significant drift: "
                "price is statistically indistinguishable from a random walk. "
                "Edges here come only from strong dislocations.")

    return Regime(
        label=label, hurst=h, trend_tstat=tstat, trend_slope_daily=slope,
        price_vs_sma200=p200, sma50_vs_sma200=s5200,
        vol_percentile=vol_pct, description=desc,
    )
