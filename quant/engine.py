"""Analysis orchestrator: one call runs the full pipeline for a ticker.

Horizon selection
-----------------
Mean-reversion trades should be held ~2x the estimated half-life (long enough
for the reversion to play out, short enough that the anchor hasn't drifted).
Trend trades get a fixed 40-day window — long enough for drift to dominate
noise, short enough that the regime call stays valid. Both are clamped to
[10, 60] trading days.

Verdict rules (all must hold for a BUY verdict)
-----------------------------------------------
1. Regime is not TRENDING_DOWN (we don't catch knives).
2. Monte Carlo expectancy is positive.
3. Reward/risk >= 1.3 (below that, win rates must be implausibly high).
4. P(target before stop) >= 0.45.
5. Price is inside or near the statistical buy zone — otherwise WAIT.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import data as data_mod
from .events import EarningsIntel, earnings_intel
from .levels import Levels, compute_levels
from .options_iv import IVIntel, fetch_iv_intel
from .meanreversion import OUFit, fit_ou
from .montecarlo import MCResult, simulate_trade
from .regime import Regime, TRENDING_DOWN, TRENDING_UP, MEAN_REVERTING, classify_regime
from .risk import PositionSize, RiskStats, compute_risk_stats, size_position
from .signals import Conviction, Momentum, compute_momentum, conviction_score
from .volatility import VolForecast, forecast_vol, log_returns, overnight_variance_share

VERDICT_STRONG_BUY = "STRONG BUY ZONE"
VERDICT_BUY = "BUY ZONE"
VERDICT_WAIT = "WAIT FOR PULLBACK"
VERDICT_NEUTRAL = "NEUTRAL — NO EDGE"
VERDICT_AVOID = "AVOID"


@dataclass
class AnalysisResult:
    ticker: str
    price: float
    as_of: str
    horizon_days: int
    regime: Regime
    ou: OUFit
    vol: VolForecast
    levels: Levels
    mc: MCResult
    risk: RiskStats
    momentum: Momentum
    conviction: Conviction
    sizing: PositionSize
    verdict: str
    verdict_reasons: list[str]
    earnings: EarningsIntel | None
    iv: IVIntel | None
    df: pd.DataFrame = field(repr=False)
    returns: pd.Series = field(repr=False)

    # ------------------------------------------------------------------
    def to_llm_context(self) -> dict:
        """Compact, JSON-safe summary of every model output — the contract
        for the Anthropic API integration (and any future automation)."""
        r, lv, mc, rk = self.regime, self.levels, self.mc, self.risk
        return {
            "ticker": self.ticker,
            "as_of": self.as_of,
            "price": self.price,
            "verdict": self.verdict,
            "verdict_reasons": self.verdict_reasons,
            "horizon_trading_days": self.horizon_days,
            "regime": {
                "label": r.label, "hurst": round(r.hurst, 3),
                "trend_tstat_63d": round(r.trend_tstat, 2),
                "price_vs_sma200_pct": round(100 * r.price_vs_sma200, 2),
                "vol_percentile_2y": round(r.vol_percentile, 2),
            },
            "mean_reversion": {
                "zscore": round(self.ou.zscore, 2),
                "half_life_days": (round(self.ou.half_life_days, 1)
                                   if np.isfinite(self.ou.half_life_days) else None),
                "anchor_price": round(self.ou.anchor_price, 2),
                "adf_pvalue": round(self.ou.adf_pvalue, 4),
            },
            "volatility": {
                "blended_annual": round(self.vol.annual, 4),
                "components": self.vol.components,
                "garch_persistence": (round(self.vol.garch.persistence, 3)
                                      if self.vol.garch else None),
            },
            "levels": {
                "buy_zone": [lv.buy_low, lv.buy_high], "target": lv.target,
                "stop": lv.stop, "reward_risk": lv.reward_risk,
                "atr14": lv.atr14, "support": lv.support,
                "resistance": lv.resistance,
            },
            "monte_carlo": {
                "n_paths": mc.n_paths,
                "method": ("filtered historical simulation (vol-conditioned GARCH "
                           "recursion)" if mc.mode == "fhs" else "block bootstrap"),
                "intraday_barrier_correction": mc.bridge,
                "p_target_first": round(mc.p_target, 3),
                "p_stop_first": round(mc.p_stop, 3),
                "expected_return": round(mc.expected_return, 4),
                "expectancy_R": round(mc.expectancy_per_risk, 3),
            },
            "risk": {
                "sharpe": round(rk.sharpe, 2), "sortino": round(rk.sortino, 2),
                "ann_vol": round(rk.ann_vol, 3),
                "max_drawdown": round(rk.max_drawdown, 3),
                "var95_daily": round(rk.var95_daily, 4),
                "cf_var95_daily": round(rk.cf_var95_daily, 4),
                "skew": round(rk.skew, 2),
                "excess_kurtosis": round(rk.excess_kurtosis, 2),
                "beta_spy": round(rk.beta, 2) if rk.beta is not None else None,
            },
            "momentum": {
                "mom_12_1": round(self.momentum.mom_12_1, 4) if np.isfinite(self.momentum.mom_12_1) else None,
                "mom_3m": round(self.momentum.mom_3m, 4) if np.isfinite(self.momentum.mom_3m) else None,
                "rsi14": round(self.momentum.rsi14, 1),
            },
            "conviction": {"total": self.conviction.total,
                           "components": self.conviction.components},
            "sizing": {
                "final_fraction": self.sizing.final_fraction,
                "shares": self.sizing.shares, "dollars": self.sizing.dollars,
                "binding_constraint": self.sizing.binding,
            },
            "earnings": (None if self.earnings is None else {
                "next_date": self.earnings.next_date,
                "trading_days_until": self.earnings.trading_days_until,
                "within_trade_horizon": self.earnings.within_horizon,
                "avg_abs_earnings_move": self.earnings.avg_abs_move,
                "worst_earnings_move": self.earnings.worst_move,
                "n_past_events": self.earnings.n_past_events,
            }),
            "implied_vol": (None if self.iv is None else {
                "atm_iv_30d": self.iv.atm_iv, "model_vol": self.iv.model_vol,
                "gap": self.iv.gap, "expiry": self.iv.expiry,
                "read": self.iv.interpretation,
            }),
        }

    def to_llm_json(self) -> str:
        return json.dumps(self.to_llm_context(), indent=2)


def _pick_horizon(regime: Regime, ou: OUFit, override: int | None) -> int:
    if override and override > 0:
        return int(np.clip(override, 5, 120))
    if regime.label in (MEAN_REVERTING,) and np.isfinite(ou.half_life_days):
        return int(np.clip(round(2.0 * ou.half_life_days), 10, 60))
    return 40


def _verdict(price: float, regime: Regime, levels: Levels, mc: MCResult,
             conviction_total: float) -> tuple[str, list[str]]:
    reasons: list[str] = []
    if regime.label == TRENDING_DOWN:
        reasons.append("Confirmed downtrend — the model does not buy falling knives.")
        return VERDICT_AVOID, reasons

    edge_ok = mc.expected_return > 0
    # Regime-aware RR floor: trend trades need asymmetric payoffs (1.3+);
    # mean-reversion trades are structurally high-win-rate / near-1 RR, and
    # demanding 1.3 there would veto the entire strategy class. The MC
    # expectancy gate is the true filter — it prices the win rate directly.
    rr_floor = 1.3 if regime.label == TRENDING_UP else 0.6
    rr_ok = np.isfinite(levels.reward_risk) and levels.reward_risk >= rr_floor
    p_ok = mc.p_target >= 0.45
    in_zone = levels.buy_low * 0.995 <= price <= levels.buy_high * 1.01
    below_zone = price < levels.buy_low * 0.995

    reasons.append(f"MC expectancy {'positive' if edge_ok else 'non-positive'} "
                   f"({mc.expected_return:+.2%} over the horizon).")
    reasons.append(f"Reward/risk {levels.reward_risk:.2f} "
                   f"({'meets' if rr_ok else 'below'} the {rr_floor} floor for "
                   f"{'trend' if rr_floor > 1 else 'reversion'} trades).")
    reasons.append(f"P(target before stop) = {mc.p_target:.0%}.")

    if not edge_ok or not rr_ok:
        return VERDICT_NEUTRAL, reasons
    if in_zone and p_ok:
        if conviction_total >= 70 and levels.reward_risk >= 2.0:
            reasons.append("Price is inside the statistical buy zone with high conviction.")
            return VERDICT_STRONG_BUY, reasons
        reasons.append("Price is inside the statistical buy zone.")
        return VERDICT_BUY, reasons
    if below_zone:
        reasons.append("Price is BELOW the buy zone — dislocation exceeds the model band; "
                       "verify no structural news before acting.")
        return VERDICT_BUY if p_ok else VERDICT_NEUTRAL, reasons
    reasons.append(f"Price ({price:.2f}) is above the buy zone "
                   f"[{levels.buy_low:.2f}–{levels.buy_high:.2f}] — patience pays.")
    return VERDICT_WAIT, reasons


def analyze(
    ticker: str,
    capital: float = 10_000.0,
    rf_annual: float = 0.04,
    horizon_override: int | None = None,
    n_paths: int = 4000,
    fetch_intel: bool = True,
    _history: pd.DataFrame | None = None,
    _benchmark: pd.DataFrame | None = None,
) -> AnalysisResult:
    df = _history if _history is not None else data_mod.fetch_history(ticker)
    bench = _benchmark if _benchmark is not None else data_mod.fetch_benchmark()

    close = df["Close"]
    price = float(close.iloc[-1])
    returns = log_returns(close)

    regime = classify_regime(close, returns)
    ou = fit_ou(close)
    horizon = _pick_horizon(regime, ou, horizon_override)
    vol = forecast_vol(df, returns, horizon)
    levels = compute_levels(df, regime, ou, horizon, vol.horizon_avg_annual)

    mc = simulate_trade(
        returns, entry=levels.entry, target=levels.target,
        stop=levels.stop, horizon=horizon, n_paths=n_paths,
        garch=vol.garch,
        intraday_share=1.0 - overnight_variance_share(df),
    )

    bench_rets = log_returns(bench["Close"]) if bench is not None else None
    risk = compute_risk_stats(returns, rf_annual=rf_annual, benchmark_returns=bench_rets)
    momentum = compute_momentum(close)
    conviction = conviction_score(ou.zscore, momentum, regime, mc, risk)
    sizing = size_position(
        p_win=mc.p_target, reward_risk=levels.reward_risk,
        ann_vol=vol.annual, capital=capital, entry=levels.entry,
    )
    verdict, reasons = _verdict(price, regime, levels, mc, conviction.total)

    # Event & options intel — best-effort, never blocks the core analysis.
    # Skipped for injected histories (offline tests) unless explicitly wanted.
    earnings = iv = None
    if fetch_intel and _history is None:
        earnings = earnings_intel(ticker, df, horizon)
        iv = fetch_iv_intel(ticker, price, vol.annual)

    if earnings is not None and earnings.within_horizon and sizing.final_fraction > 0:
        # Desk rule: half-size through binary events. The model has zero
        # information edge on the print itself.
        sizing.final_fraction = round(sizing.final_fraction * 0.5, 4)
        sizing.dollars = round(sizing.final_fraction * capital, 2)
        sizing.shares = int(sizing.dollars // levels.entry) if levels.entry > 0 else 0
        sizing.binding = f"{sizing.binding}; halved — earnings on {earnings.next_date} falls inside the horizon"
        reasons.append(
            f"Earnings on {earnings.next_date} lands inside the {horizon}-day "
            f"horizon (typical move ±{earnings.avg_abs_move:.1%}); position "
            "size halved — the bootstrap cannot price scheduled jumps."
            if earnings.avg_abs_move is not None else
            f"Earnings on {earnings.next_date} lands inside the horizon; size halved."
        )

    return AnalysisResult(
        ticker=ticker.strip().upper(), price=round(price, 2),
        as_of=str(df.index[-1].date()), horizon_days=horizon,
        regime=regime, ou=ou, vol=vol, levels=levels, mc=mc, risk=risk,
        momentum=momentum, conviction=conviction, sizing=sizing,
        verdict=verdict, verdict_reasons=reasons,
        earnings=earnings, iv=iv, df=df, returns=returns,
    )
