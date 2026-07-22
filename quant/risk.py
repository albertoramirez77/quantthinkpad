"""Risk metrics and position sizing.

Cornish-Fisher VaR
------------------
Plain historical VaR at 95% ignores what single stocks actually do: skew and
excess kurtosis. The Cornish-Fisher expansion adjusts the Gaussian quantile
using the sample's own skew/kurtosis, giving a "modified VaR" that widens for
fat-tailed, left-skewed names. We report both — a large gap between them is
itself a tail-risk warning.

Position sizing: fractional Kelly with a volatility cap
-------------------------------------------------------
Kelly gives the growth-optimal bet fraction for a binary trade with win
probability p and reward/risk R:  f* = p - (1-p)/R.
Full Kelly is famously overaggressive when p and R are estimated (they always
are), so we use quarter-Kelly — the standard practitioner compromise that
gives ~95% of the growth at a fraction of the drawdown variance. The result
is then capped by a volatility budget (position's vol contribution <= 10% of
portfolio) and a hard 25% concentration limit. The binding constraint is
reported so you can see *why* the size is what it is.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

TRADING_DAYS = 252


@dataclass
class RiskStats:
    ann_return: float
    ann_vol: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float
    var95_daily: float          # historical, as positive fraction
    cvar95_daily: float
    cf_var95_daily: float       # Cornish-Fisher modified VaR
    skew: float
    excess_kurtosis: float
    beta: float | None
    corr_spy: float | None


def compute_risk_stats(
    returns: pd.Series,
    rf_annual: float = 0.04,
    benchmark_returns: pd.Series | None = None,
) -> RiskStats:
    r = returns.dropna()
    mu_d = float(r.mean())
    sd_d = float(r.std())
    ann_ret = mu_d * TRADING_DAYS
    ann_vol = sd_d * np.sqrt(TRADING_DAYS)

    rf_d = rf_annual / TRADING_DAYS
    excess = r - rf_d
    sharpe = float(excess.mean() / sd_d * np.sqrt(TRADING_DAYS)) if sd_d > 0 else 0.0
    downside = r[r < rf_d] - rf_d
    dd_sd = float(np.sqrt((downside**2).mean())) if len(downside) > 3 else sd_d
    sortino = float(excess.mean() / dd_sd * np.sqrt(TRADING_DAYS)) if dd_sd > 0 else 0.0

    cum = np.exp(r.cumsum())
    peak = cum.cummax()
    mdd = float((cum / peak - 1.0).min())
    calmar = float(ann_ret / abs(mdd)) if mdd < 0 else 0.0

    var95 = float(-np.percentile(r, 5))
    tail = r[r <= -var95]
    cvar95 = float(-tail.mean()) if len(tail) else var95

    s = float(stats.skew(r))
    k = float(stats.kurtosis(r))  # excess kurtosis
    z = stats.norm.ppf(0.05)
    z_cf = (z + (z**2 - 1) * s / 6.0
            + (z**3 - 3 * z) * k / 24.0
            - (2 * z**3 - 5 * z) * (s**2) / 36.0)
    cf_var95 = float(-(mu_d + z_cf * sd_d))

    beta = corr = None
    if benchmark_returns is not None:
        joined = pd.concat([r, benchmark_returns], axis=1, join="inner").dropna()
        if len(joined) > 60:
            rr, bb = joined.iloc[:, 0], joined.iloc[:, 1]
            bvar = float(bb.var())
            beta = float(rr.cov(bb) / bvar) if bvar > 0 else None
            corr = float(rr.corr(bb))

    return RiskStats(
        ann_return=ann_ret, ann_vol=ann_vol, sharpe=sharpe, sortino=sortino,
        max_drawdown=mdd, calmar=calmar,
        var95_daily=var95, cvar95_daily=cvar95, cf_var95_daily=cf_var95,
        skew=s, excess_kurtosis=k, beta=beta, corr_spy=corr,
    )


@dataclass
class PositionSize:
    kelly_full: float
    kelly_quarter: float
    vol_cap: float
    final_fraction: float     # of capital, 0..0.25
    dollars: float
    shares: int
    binding: str              # which constraint bound: kelly / vol / hard cap / no edge


def size_position(
    p_win: float,
    reward_risk: float,
    ann_vol: float,
    capital: float,
    entry: float,
    vol_budget: float = 0.10,
    hard_cap: float = 0.25,
) -> PositionSize:
    if reward_risk is None or not np.isfinite(reward_risk) or reward_risk <= 0:
        kelly = 0.0
    else:
        kelly = p_win - (1.0 - p_win) / reward_risk
    kelly = max(kelly, 0.0)
    quarter = 0.25 * kelly
    vol_cap = vol_budget / ann_vol if ann_vol > 0 else hard_cap

    final = min(quarter, vol_cap, hard_cap)
    if kelly <= 0:
        binding, final = "no positive edge — size is zero", 0.0
    elif final == quarter:
        binding = "quarter-Kelly"
    elif final == vol_cap:
        binding = f"volatility budget ({vol_budget:.0%} portfolio vol)"
    else:
        binding = f"hard concentration cap ({hard_cap:.0%})"

    dollars = final * capital
    shares = int(dollars // entry) if entry > 0 else 0
    return PositionSize(
        kelly_full=round(kelly, 4), kelly_quarter=round(quarter, 4),
        vol_cap=round(vol_cap, 4), final_fraction=round(final, 4),
        dollars=round(dollars, 2), shares=shares, binding=binding,
    )
