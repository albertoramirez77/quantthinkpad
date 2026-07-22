"""Momentum indicators and the composite conviction score.

The conviction score is a transparent 0-100 weighted blend. Weights reflect
what actually predicts short-horizon trade outcomes:

- Monte Carlo edge (30%): the only component that directly measures the
  proposed trade's expectancy — it deserves the largest weight.
- Valuation stretch (20%): the OU z-score. Cheap vs its own anchor.
- Momentum quality (20%): 12-1 momentum (the classic academic factor — skip
  the last month to avoid short-term reversal contamination) plus RSI.
- Regime alignment (15%): is the trade type appropriate for the regime?
- Risk quality (15%): penalizes fat left tails (Cornish-Fisher vs Gaussian
  VaR gap) and deep historical drawdowns.

Every component is exposed in the UI — a score you can't decompose is a
score you can't trust.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .regime import Regime, TRENDING_UP, TRENDING_DOWN, MEAN_REVERTING
from .risk import RiskStats
from .montecarlo import MCResult


def rsi_wilder(close: pd.Series, n: int = 14) -> float:
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / n, adjust=False).mean()
    rs = gain.iloc[-1] / loss.iloc[-1] if loss.iloc[-1] > 0 else np.inf
    return float(100.0 - 100.0 / (1.0 + rs))


@dataclass
class Momentum:
    mom_12_1: float     # 12-month return excluding the last month
    mom_6m: float
    mom_3m: float
    mom_1m: float
    rsi14: float


def compute_momentum(close: pd.Series) -> Momentum:
    def ret(days_back: int, skip: int = 0) -> float:
        if len(close) <= days_back:
            return float("nan")
        end = close.iloc[-1 - skip] if skip else close.iloc[-1]
        return float(end / close.iloc[-1 - days_back] - 1.0)

    return Momentum(
        mom_12_1=ret(252, skip=21),
        mom_6m=ret(126),
        mom_3m=ret(63),
        mom_1m=ret(21),
        rsi14=rsi_wilder(close),
    )


def _logistic(x: float, scale: float) -> float:
    """Map real line -> 0..100 with a tunable slope."""
    return float(100.0 / (1.0 + np.exp(-x / scale)))


@dataclass
class Conviction:
    total: float
    components: dict[str, float]
    weights: dict[str, float]


WEIGHTS = {"mc_edge": 0.30, "valuation": 0.20, "momentum": 0.20,
           "regime": 0.15, "risk": 0.15}


def conviction_score(
    zscore: float,
    momentum: Momentum,
    regime: Regime,
    mc: MCResult,
    risk: RiskStats,
) -> Conviction:
    # Valuation: z=-2 -> ~93, z=0 -> 50, z=+2 -> ~7
    valuation = float(np.clip(50.0 - 22.5 * zscore, 0.0, 100.0))

    # Momentum: 12-1 momentum through a logistic (+-40% annualized ~ saturation),
    # nudged by RSI (oversold adds, overbought subtracts a little).
    m = momentum.mom_12_1 if np.isfinite(momentum.mom_12_1) else momentum.mom_6m
    mom_core = _logistic(m, 0.20) if np.isfinite(m) else 50.0
    rsi_adj = np.clip((50.0 - momentum.rsi14) * 0.3, -10.0, 10.0)
    mom_score = float(np.clip(mom_core + rsi_adj, 0.0, 100.0))

    regime_map = {TRENDING_UP: 80.0, MEAN_REVERTING: 65.0,
                  TRENDING_DOWN: 10.0, "RANDOM_WALK": 40.0}
    regime_score = regime_map.get(regime.label, 40.0)
    if regime.vol_percentile > 0.85:  # crisis-vol regimes: everything is less reliable
        regime_score *= 0.7

    # MC edge: expectancy in R-multiples through a logistic (0.5R ~ strong)
    mc_score = _logistic(mc.expectancy_per_risk, 0.35) if np.isfinite(mc.expectancy_per_risk) else 50.0

    # Risk quality: penalize CF-vs-historical VaR gap (hidden tail) and deep drawdowns
    tail_gap = max(risk.cf_var95_daily - risk.var95_daily, 0.0) / max(risk.var95_daily, 1e-6)
    risk_score = float(np.clip(85.0 - 120.0 * tail_gap + 60.0 * min(risk.max_drawdown + 0.5, 0.0), 0.0, 100.0))

    comps = {
        "mc_edge": round(mc_score, 1),
        "valuation": round(valuation, 1),
        "momentum": round(mom_score, 1),
        "regime": round(regime_score, 1),
        "risk": round(risk_score, 1),
    }
    total = sum(comps[k] * WEIGHTS[k] for k in WEIGHTS)
    return Conviction(total=round(total, 1), components=comps, weights=dict(WEIGHTS))
