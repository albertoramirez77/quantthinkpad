"""Walk-forward backtester for the production signal rules.

Design principles (each one closes a classic backtest fraud)
-------------------------------------------------------------
1. NO RULE DRIFT: the backtest calls the exact production functions —
   classify_regime, fit_ou, compute_levels — on historical slices. What you
   test is literally what the dashboard trades. (Only two substitutions for
   speed, both documented: EWMA vol instead of the GARCH blend, and the ADF
   diagnostic is skipped; neither changes entries or exits in MR regimes.)
2. NO LOOKAHEAD: parameters at day t are computed from data through the
   *previous* close only. A signal fires on today's close; the entry is at
   TOMORROW'S OPEN. You can't trade a close you needed to observe to signal.
3. CONSERVATIVE FILLS: if a day's bar touches both stop and target, the stop
   is assumed to hit first. Gap-throughs fill at the open, not at your level.
4. COSTS: every fill pays `cost_bps` (default 5bp per side).
5. FROZEN LEVELS: target/stop lock at entry, exactly as you would trade it.
   Parameters keep refreshing in the background only to generate the *next*
   signal after a flat.

What is (deliberately) NOT replayed: the Monte Carlo expectancy gate. It is
too slow per-day, and it is itself derived from these levels — the backtest
validates the levels and zone mechanics that everything else sits on. The
computable part of the live gate (reward/risk >= rr_min) IS applied.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .levels import Levels, compute_levels
from .meanreversion import fit_ou
from .regime import classify_regime, TRENDING_DOWN, TRENDING_UP
from .volatility import ewma_vol_annual, log_returns, TRADING_DAYS


@dataclass
class Trade:
    entry_date: str
    exit_date: str
    entry: float
    exit: float
    stop: float
    target: float
    horizon: int
    exit_reason: str          # 'target' | 'stop' | 'time' | 'end'
    regime_at_entry: str
    pnl_pct: float            # net of costs
    r_multiple: float         # pnl / (entry - stop) risk unit


@dataclass
class BacktestResult:
    ticker: str
    start: str
    end: str
    n_trades: int
    hit_rate: float                   # target exits / decided trades
    hit_rate_ci: tuple[float, float]  # 95% Wilson interval
    avg_win_pct: float
    avg_loss_pct: float
    expectancy_r: float               # mean R-multiple per trade
    profit_factor: float
    exposure: float                   # fraction of days in the market
    strat_return: float               # total, net of costs
    bh_return: float                  # buy & hold over the same window
    strat_cagr: float
    bh_cagr: float
    strat_sharpe: float
    strat_max_dd: float
    bh_max_dd: float
    trades: list[Trade] = field(default_factory=list)
    equity: pd.Series = field(default_factory=pd.Series, repr=False)
    bh_equity: pd.Series = field(default_factory=pd.Series, repr=False)
    notes: list[str] = field(default_factory=list)


@dataclass
class _Params:
    regime_label: str
    levels: Levels
    horizon: int


def _wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion — the honest way
    to report a hit rate from a small number of trades."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _pick_horizon_bt(regime_label: str, half_life: float) -> int:
    # Mirrors engine._pick_horizon without importing app-level state.
    if regime_label == "MEAN_REVERTING" and np.isfinite(half_life):
        return int(np.clip(round(2.0 * half_life), 10, 60))
    return 40


def _params_at(sl: pd.DataFrame) -> _Params:
    """Production parameters computed from a historical slice (trailing ~3y
    for speed; every estimator inside already uses its own trailing window)."""
    sl = sl.tail(756)
    close = sl["Close"]
    rets = log_returns(close)
    regime = classify_regime(close, rets)
    ou = fit_ou(close, run_adf=False)
    horizon = _pick_horizon_bt(regime.label, ou.half_life_days)
    vol_ann = ewma_vol_annual(rets)
    levels = compute_levels(sl, regime, ou, horizon, vol_ann)
    return _Params(regime_label=regime.label, levels=levels, horizon=horizon)


def run_backtest(
    df: pd.DataFrame,
    ticker: str = "",
    cost_bps: float = 5.0,
    warmup: int = 504,
    refresh_every: int = 5,
    rr_min_trend: float = 1.3,
    rr_min_reversion: float = 0.6,
    zone_tolerance: float = 1.01,
) -> BacktestResult:
    n = len(df)
    if n < warmup + 60:
        raise ValueError(
            f"Need at least {warmup + 60} bars to backtest (have {n}); "
            "the warmup window must never be traded."
        )

    open_ = df["Open"].to_numpy()
    high = df["High"].to_numpy()
    low = df["Low"].to_numpy()
    close = df["Close"].to_numpy()
    dates = df.index
    cost = cost_bps / 10_000.0

    params: _Params | None = None
    signal_params: _Params | None = None  # snapshot of the params that fired the signal
    in_trade = False
    pending_entry = False
    entry_px = tgt = stp = 0.0
    entry_t = entry_horizon = 0
    entry_regime = ""
    trades: list[Trade] = []
    # Daily log return of the strategy (0 when flat), for equity/Sharpe/DD.
    strat_lr = np.zeros(n)

    def _close_trade(t: int, exit_px_gross: float, reason: str) -> None:
        nonlocal in_trade
        exit_px = exit_px_gross * (1.0 - cost)
        pnl = exit_px / entry_px - 1.0
        risk = (entry_px - stp) / entry_px
        trades.append(Trade(
            entry_date=str(dates[entry_t].date()), exit_date=str(dates[t].date()),
            entry=round(entry_px, 4), exit=round(exit_px, 4),
            stop=round(stp, 4), target=round(tgt, 4), horizon=entry_horizon,
            exit_reason=reason, regime_at_entry=entry_regime,
            pnl_pct=pnl, r_multiple=pnl / risk if risk > 1e-9 else 0.0,
        ))
        # Exit-day return: from the last mark (yesterday's close), or from
        # the entry fill when the trade opens and closes on the same day.
        base = entry_px if t == entry_t else close[t - 1]
        strat_lr[t] = np.log(exit_px / base)
        in_trade = False

    for t in range(warmup, n):
        # Parameters known at today's open: data through YESTERDAY's close.
        if (t - warmup) % refresh_every == 0:
            params = _params_at(df.iloc[:t])

        # --- execute a pending entry at today's open -----------------------
        if pending_entry and not in_trade:
            pending_entry = False
            lv = signal_params.levels  # the levels that actually fired the signal
            o = open_[t]
            # Don't chase a gap above the zone; a gap below is a better fill.
            if o <= lv.buy_high * zone_tolerance and o > lv.stop:
                entry_px = o * (1.0 + cost)
                tgt, stp = lv.target, lv.stop
                entry_horizon = signal_params.horizon
                entry_regime = signal_params.regime_label
                entry_t = t
                in_trade = True

        # --- manage an open position with today's bar ----------------------
        if in_trade:
            exited = False
            # Stop first (conservative when both touch). Gap checks at the
            # open only apply after the entry day — the entry itself was the
            # open, so a same-day "gap" is impossible by construction.
            if open_[t] <= stp and t > entry_t:
                _close_trade(t, open_[t], "stop"); exited = True   # gap through stop
            elif low[t] <= stp:
                _close_trade(t, stp, "stop"); exited = True
            elif open_[t] >= tgt and t > entry_t:
                _close_trade(t, open_[t], "target"); exited = True  # gap through target
            elif high[t] >= tgt:
                _close_trade(t, tgt, "target"); exited = True
            elif t - entry_t >= entry_horizon:
                _close_trade(t, close[t], "time"); exited = True
            elif t == n - 1:
                _close_trade(t, close[t], "end"); exited = True
            if not exited:
                # Mark-to-market daily log return while holding.
                if t == entry_t:
                    strat_lr[t] = np.log(close[t] / entry_px)
                else:
                    strat_lr[t] = np.log(close[t] / close[t - 1])
            continue  # never signal on a day we were in (or just exited) a trade

        # --- flat: evaluate today's close for a new signal ------------------
        lv = params.levels
        rr_floor = rr_min_trend if params.regime_label == TRENDING_UP else rr_min_reversion
        if (
            params.regime_label != TRENDING_DOWN
            and np.isfinite(lv.reward_risk) and lv.reward_risk >= rr_floor
            and lv.buy_low <= close[t] <= lv.buy_high
            and close[t] > lv.stop
        ):
            pending_entry = True       # enter at tomorrow's open
            signal_params = params     # freeze the levels that fired

    # ---------------------------------------------------------------- stats
    window = slice(warmup, n)
    idx = dates[window]
    equity = pd.Series(np.exp(np.cumsum(strat_lr[window])), index=idx)
    bh_lr = np.diff(np.log(close), prepend=np.log(close[0]))
    bh_equity = pd.Series(np.exp(np.cumsum(bh_lr[window])), index=idx)

    decided = [tr for tr in trades if tr.exit_reason in ("target", "stop")]
    wins = [tr for tr in trades if tr.pnl_pct > 0]
    losses = [tr for tr in trades if tr.pnl_pct <= 0]
    k_target = sum(1 for tr in decided if tr.exit_reason == "target")

    gross_win = sum(tr.pnl_pct for tr in wins)
    gross_loss = -sum(tr.pnl_pct for tr in losses)
    years = max(len(idx) / TRADING_DAYS, 1e-9)
    sd = float(np.std(strat_lr[window]))

    def _max_dd(eq: pd.Series) -> float:
        return float((eq / eq.cummax() - 1.0).min()) if len(eq) else 0.0

    days_in_market = int(np.count_nonzero(strat_lr[window]))

    notes = []
    if len(trades) < 15:
        notes.append(
            f"Only {len(trades)} trades — the Wilson interval below is doing "
            "heavy lifting; treat point estimates as suggestive, not proven."
        )
    if any(tr.exit_reason == "end" for tr in trades):
        notes.append("Last trade was force-closed at the end of the sample.")

    return BacktestResult(
        ticker=ticker, start=str(idx[0].date()), end=str(idx[-1].date()),
        n_trades=len(trades),
        hit_rate=k_target / len(decided) if decided else float("nan"),
        hit_rate_ci=_wilson_ci(k_target, len(decided)),
        avg_win_pct=float(np.mean([tr.pnl_pct for tr in wins])) if wins else 0.0,
        avg_loss_pct=float(np.mean([tr.pnl_pct for tr in losses])) if losses else 0.0,
        expectancy_r=float(np.mean([tr.r_multiple for tr in trades])) if trades else 0.0,
        profit_factor=gross_win / gross_loss if gross_loss > 1e-12 else float("inf") if gross_win > 0 else 0.0,
        exposure=days_in_market / max(len(idx), 1),
        strat_return=float(equity.iloc[-1] - 1.0),
        bh_return=float(bh_equity.iloc[-1] - 1.0),
        strat_cagr=float(equity.iloc[-1] ** (1 / years) - 1.0),
        bh_cagr=float(bh_equity.iloc[-1] ** (1 / years) - 1.0),
        strat_sharpe=float(np.mean(strat_lr[window]) / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else 0.0,
        strat_max_dd=_max_dd(equity),
        bh_max_dd=_max_dd(bh_equity),
        trades=trades, equity=equity, bh_equity=bh_equity, notes=notes,
    )
