"""Entry / target / stop engine.

Philosophy
----------
Levels must come from a statistical model of where price is likely to travel,
bounded by realistic volatility — never from arbitrary percentages.

- Buy zone: where the OU model says the stock is statistically cheap relative
  to its own anchor (mean-reversion regimes), or the pullback band between the
  20d and 50d EMAs (uptrends — you buy trend retracements, not extensions).
- Target: the OU anchor (the magnet price) for reversion trades; a
  drift + volatility projection for trend trades. Both are capped by the
  nearest high-volume node above, because dense prior volume acts as
  resistance — positions acquired there create supply as price returns to it.
- Stop: 2.5x ATR(14) below entry, pushed below the nearest high-volume support
  node when one sits close. The 2.5x multiple is chosen so the stop sits
  outside one-day noise (a ~99% one-day move at typical vol), i.e. it should
  only trigger when the *thesis* is wrong, not the timing.

Volume profile via weighted KDE
-------------------------------
Support/resistance here is not chart-pattern folklore: we estimate the density
of traded volume by price over the past year (a Gaussian KDE weighted by
volume) and take its local maxima. These high-volume nodes (HVNs) are prices
where a large amount of inventory changed hands — empirically where price
stalls and reverses, because that's where trapped/anchored positions sit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.stats import gaussian_kde

from .meanreversion import OUFit
from .regime import Regime, TRENDING_UP, TRENDING_DOWN, MEAN_REVERTING


def atr(df: pd.DataFrame, n: int = 14) -> float:
    """Wilder's Average True Range."""
    h, l, c = df["High"], df["Low"], df["Close"]
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    return float(tr.ewm(alpha=1.0 / n, adjust=False).mean().iloc[-1])


@dataclass
class VolumeNode:
    price: float
    strength: float  # relative density, 1.0 = strongest node


def volume_profile(df: pd.DataFrame, lookback: int = 252, n_grid: int = 240) -> list[VolumeNode]:
    d = df.tail(lookback)
    prices = d["Close"].to_numpy()
    vols = d["Volume"].to_numpy().astype(float)
    if len(prices) < 30 or vols.sum() <= 0 or np.ptp(prices) <= 0:
        return []
    w = vols / vols.sum()
    try:
        kde = gaussian_kde(prices, weights=w, bw_method=0.15)
    except Exception:
        return []
    grid = np.linspace(prices.min(), prices.max(), n_grid)
    dens = kde(grid)
    if dens.max() <= 0:
        return []
    peaks, props = find_peaks(dens, prominence=0.05 * dens.max())
    nodes = [VolumeNode(price=float(grid[i]), strength=float(dens[i] / dens.max()))
             for i in peaks]
    nodes.sort(key=lambda n: -n.strength)
    return nodes


def _nearest_below(nodes: list[VolumeNode], price: float) -> VolumeNode | None:
    below = [n for n in nodes if n.price < price]
    return max(below, key=lambda n: n.price) if below else None


def _nearest_above(nodes: list[VolumeNode], price: float) -> VolumeNode | None:
    above = [n for n in nodes if n.price > price]
    return min(above, key=lambda n: n.price) if above else None


@dataclass
class Levels:
    buy_low: float
    buy_high: float
    entry: float            # midpoint of the buy zone, used for sizing/MC
    target: float
    stop: float
    atr14: float
    reward_risk: float
    support: float | None   # nearest HVN below current price
    resistance: float | None
    nodes: list[VolumeNode] = field(default_factory=list)
    rationale: dict[str, str] = field(default_factory=dict)


def compute_levels(
    df: pd.DataFrame,
    regime: Regime,
    ou: OUFit,
    horizon_days: int,
    vol_horizon_annual: float,
) -> Levels:
    close = df["Close"]
    price = float(close.iloc[-1])
    a = atr(df, 14)
    nodes = volume_profile(df)
    sup = _nearest_below(nodes, price)
    res = _nearest_above(nodes, price)

    # sd of the log return over the horizon, from the blended vol forecast
    sigma_h = vol_horizon_annual * np.sqrt(horizon_days / 252.0)
    anchor = ou.anchor_price
    rationale: dict[str, str] = {}

    if regime.label == TRENDING_UP:
        ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
        ema50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1])
        buy_low = min(ema50, ema20)
        buy_high = min(max(ema50, ema20), price)
        rationale["entry"] = (
            "Uptrend: buy the pullback band between the 20d and 50d EMAs — "
            "in confirmed trends, retracements to this band are where the "
            "reward/risk of rejoining the trend is best. Chasing extensions "
            "above the band gives back most of the edge."
        )
        entry = 0.5 * (buy_low + buy_high)
        # Project the (heavily shrunk) regression drift over the horizon and
        # cap at a 1.5-sigma move — drift estimates are the noisiest number
        # in finance, so we haircut them 50% before trusting them at all.
        drift = 0.5 * regime.trend_slope_daily * horizon_days
        target = entry * float(np.exp(min(drift, 1.5 * sigma_h)))
        target = max(target, entry * float(np.exp(0.5 * sigma_h)))  # floor: half a sigma
        rationale["target"] = (
            "Trend projection: the 63d regression drift, haircut by 50% "
            "(drift estimates are extremely noisy), projected over the "
            f"{horizon_days}-day horizon and capped at a 1.5-sigma move."
        )
        stop = entry - 2.5 * a
        if sup is not None and sup.price < entry and (entry - sup.price) < 3.5 * a:
            stop = min(stop, sup.price - 0.5 * a)
        rationale["stop"] = (
            "2.5x ATR(14) below entry — outside ~99% of one-day noise, so it "
            "triggers on thesis failure, not turbulence. Pushed below the "
            "nearest high-volume support node when one sits close."
        )

    elif regime.label == TRENDING_DOWN:
        # Long-only tool: we do not fabricate a long setup in a downtrend.
        # Show where the statistical floor would be, clearly labelled.
        buy_low = anchor * float(np.exp(-2.0 * ou.sigma_eq))
        buy_high = anchor * float(np.exp(-1.25 * ou.sigma_eq))
        if sup is not None:
            buy_low = min(buy_low, sup.price)
        entry = 0.5 * (buy_low + buy_high)
        target = anchor
        stop = entry - 2.5 * a
        rationale["entry"] = (
            "Downtrend — the model recommends standing aside. The zone shown "
            "is a *hypothetical* deep-value band (2 stationary sigmas below "
            "the anchor, at volume support) for watchlist purposes only. "
            "Falling knives are cheap for a reason."
        )
        rationale["target"] = "The anchor (fair-value magnet) — reversion target if a base forms."
        rationale["stop"] = "2.5x ATR below the hypothetical entry."

    else:  # MEAN_REVERTING or RANDOM_WALK
        z_lo, z_hi = (1.5, 0.75) if regime.label == MEAN_REVERTING else (2.0, 1.25)
        buy_low = anchor * float(np.exp(-z_lo * ou.sigma_eq))
        buy_high = anchor * float(np.exp(-z_hi * ou.sigma_eq))
        entry = 0.5 * (buy_low + buy_high)
        rationale["entry"] = (
            f"Statistical value zone: {z_hi:.2f} to {z_lo:.2f} stationary sigmas "
            "below the OU anchor. Deep enough that reversion edge survives "
            "costs; historically the sweet spot for reversion entries. "
            + ("(Bands widened: the random-walk regime demands a larger "
               "dislocation before any edge exists.)" if regime.label != MEAN_REVERTING else "")
        )
        target = anchor
        if res is not None and res.price < anchor:
            target = 0.5 * (res.price + anchor)
            rationale["target"] = (
                "The OU anchor is the natural magnet, but a high-volume node "
                "sits between entry and anchor — supply there argues for "
                "taking profit into it, so the target is set halfway."
            )
        else:
            rationale["target"] = (
                "The OU anchor — the volume-weighted fair value the residual "
                f"process reverts to with a half-life of "
                f"{ou.half_life_days:.0f} days."
                if np.isfinite(ou.half_life_days) else
                "The OU anchor (note: estimated half-life is unstable)."
            )
        # Stop in the SAME unit system as entry and target: one full
        # stationary sigma beyond the zone bottom. Mean-reversion trades are
        # structurally high-win-rate / near-1 reward-risk — an ATR-based stop
        # here mixes unit systems and silently destroys the geometry.
        stop = anchor * float(np.exp(-(z_lo + 1.0) * ou.sigma_eq))
        if sup is not None and stop < sup.price < buy_low:
            stop = sup.price - 0.25 * a  # volume support just below: tuck under it
        rationale["stop"] = (
            f"One stationary sigma beyond the zone bottom ({z_lo + 1.0:.2f} sigmas "
            "below the anchor): if price gets that far, the stationarity "
            "assumption itself is broken — exit, don't average down. "
            "(Tucked under the nearest volume-support node when one sits inside "
            "that band.)"
        )

    # Sanity ordering: stop < buy_low <= buy_high, target > entry
    stop = min(stop, buy_low * 0.995)
    if buy_high < buy_low:
        buy_low, buy_high = buy_high, buy_low
    target = max(target, entry * 1.001)

    risk = entry - stop
    reward = target - entry
    rr = float(reward / risk) if risk > 0 else float("nan")

    return Levels(
        buy_low=round(buy_low, 2), buy_high=round(buy_high, 2),
        entry=round(0.5 * (buy_low + buy_high), 2),
        target=round(target, 2), stop=round(stop, 2),
        atr14=round(a, 2), reward_risk=round(rr, 2),
        support=round(sup.price, 2) if sup else None,
        resistance=round(res.price, 2) if res else None,
        nodes=nodes, rationale=rationale,
    )
