"""Monte Carlo trade evaluation — filtered historical simulation with
Brownian-bridge barrier correction.

Two documented biases in the naive approach, and their fixes
------------------------------------------------------------
1. UNCONDITIONAL RESAMPLING mixes volatility regimes: a path starting in a
   calm market gets 2022-crisis days spliced in at full size, so every
   probability is computed under the wrong vol state.

   Fix: Filtered Historical Simulation (Barone-Adesi, Giannopoulos & Vosper).
   Standardize each historical return by its GARCH conditional volatility:
       z_t = (r_t - mu) / sigma_t
   The z's carry the real fat tails and skew but are (approximately) free of
   the vol level. Block-bootstrap the z's (mean block 5d, preserving residual
   autocorrelation), then re-volatilize through the GARCH recursion itself:
       sigma*_tau^2 = omega + alpha * (sigma*_{tau-1} z*_{tau-1})^2
                            + beta * sigma*_{tau-1}^2
   so simulated shocks feed back into simulated variance. Paths start at
   TODAY'S conditional vol, cluster realistically, and mean-revert toward
   the long-run level at the fitted rate. Falls back to the plain block
   bootstrap when GARCH did not converge.

2. CLOSE-ONLY BARRIER CHECKS miss intraday touches: a path that trades
   through the target at 11am and closes below it counts as a miss, biasing
   both P(target) and P(stop) low.

   Fix: the Brownian-bridge touch probability from barrier-option pricing.
   Between consecutive log closes x0, x1 (both on the safe side of barrier
   b), the probability the continuous bridge touched b is
       P(touch) = exp(-2 (b - x0)(b - x1) / v)
   with v the step's log variance. One refinement the textbook treatment
   misses: the overnight gap is a jump, not a path — you cannot be filled
   inside it — so v is scaled by the stock's measured INTRADAY variance
   share (from the Yang-Zhang decomposition). If both barriers register a
   touch in the same step, the stop is deemed hit first (conservative, and
   consistent with the backtester's fill rules).

Drift is still shrunk 75% toward zero — estimation error in the mean return
dominates everything else, and no amount of path realism fixes that.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .volatility import GarchResult, TRADING_DAYS


@dataclass
class MCResult:
    p_target: float          # probability target is hit before stop
    p_stop: float            # probability stop is hit before target
    p_neither: float
    expected_return: float   # mean strategy return per path (decimal)
    median_return: float
    expectancy_per_risk: float   # expected return / (entry-stop)/entry — R multiple
    terminal_prices: np.ndarray  # for the distribution histogram
    percentile_paths: dict[str, np.ndarray]  # p5/p25/p50/p75/p95 fan chart
    sample_paths: np.ndarray     # small sample for spaghetti plot
    n_paths: int
    horizon: int
    mode: str                # 'fhs' (vol-conditioned) or 'bootstrap' (fallback)
    bridge: bool             # intraday touch correction applied
    intraday_share: float    # fraction of daily variance the bridge may use


def _stationary_bootstrap_indices(
    n_obs: int, horizon: int, n_paths: int, avg_block: float, rng: np.random.Generator
) -> np.ndarray:
    """(n_paths, horizon) index matrix. Geometric block continuation
    (Politis-Romano stationary bootstrap)."""
    idx = np.empty((n_paths, horizon), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n_obs, size=n_paths)
    p_new = 1.0 / avg_block
    for t in range(1, horizon):
        new_block = rng.random(n_paths) < p_new
        idx[:, t] = np.where(
            new_block,
            rng.integers(0, n_obs, size=n_paths),
            (idx[:, t - 1] + 1) % n_obs,
        )
    return idx


def _generate_returns(
    r: np.ndarray,
    horizon: int,
    n_paths: int,
    garch: GarchResult | None,
    avg_block: float,
    drift_shrink: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Simulated daily log returns and per-step daily variance.

    Returns (rets [n_paths, H], step_var [n_paths, H], mode)."""
    mu = r.mean()
    mu_used = drift_shrink * mu

    usable = (
        garch is not None
        and garch.converged
        and len(garch.sigma2_path) == len(r)
        and 0.0 < garch.persistence < 0.999
    )
    if usable:
        sigma = np.sqrt(np.maximum(garch.sigma2_path, 1e-12))
        z = np.clip((r - mu) / sigma, -8.0, 8.0)   # standardized residuals
        idx = _stationary_bootstrap_indices(len(z), horizon, n_paths, avg_block, rng)
        z_star = z[idx]

        # Daily-variance GARCH parameters (fit was in percent units; only
        # omega carries dimension).
        omega_d = garch.omega / 100.0**2
        alpha, beta = garch.alpha, garch.beta
        v = np.full(n_paths, (garch.current_vol_annual / np.sqrt(TRADING_DAYS)) ** 2)

        rets = np.empty((n_paths, horizon))
        step_var = np.empty((n_paths, horizon))
        for tau in range(horizon):
            step_var[:, tau] = v
            shock = np.sqrt(v) * z_star[:, tau]
            rets[:, tau] = mu_used + shock
            v = omega_d + alpha * shock**2 + beta * v
        return rets, step_var, "fhs"

    # Fallback: plain stationary block bootstrap of raw returns.
    idx = _stationary_bootstrap_indices(len(r), horizon, n_paths, avg_block, rng)
    rets = (r - mu)[idx] + mu_used
    step_var = np.full((n_paths, horizon), float(r.var()))
    return rets, step_var, "bootstrap"


def simulate_trade(
    returns: pd.Series,
    entry: float,
    target: float,
    stop: float,
    horizon: int,
    n_paths: int = 4000,
    garch: GarchResult | None = None,
    intraday_share: float = 0.75,
    use_bridge: bool = True,
    avg_block: float = 5.0,
    drift_shrink: float = 0.25,
    seed: int = 7,
) -> MCResult:
    r = returns.dropna().to_numpy()
    rng = np.random.default_rng(seed)

    rets, step_var, mode = _generate_returns(
        r, horizon, n_paths, garch, avg_block, drift_shrink, rng)

    log_e, log_u, log_l = np.log(entry), np.log(target), np.log(stop)
    x_prev = np.zeros(n_paths)                      # log price relative to entry
    log_paths = np.cumsum(rets, axis=1)
    prices = entry * np.exp(log_paths)

    alive = np.ones(n_paths, dtype=bool)
    hit_day = np.full(n_paths, horizon + 1)
    hit_type = np.zeros(n_paths, dtype=np.int8)     # +1 target, -1 stop
    b_u = log_u - log_e                              # barriers in relative log units
    b_l = log_l - log_e

    for tau in range(horizon):
        if not alive.any():
            break
        x_new = log_paths[:, tau]
        a = alive

        # Close-through hits (certain). Stop priority is impossible to
        # violate here since stop < target always.
        stop_close = a & (x_new <= b_l)
        tgt_close = a & ~stop_close & (x_new >= b_u)

        # Brownian-bridge touch for paths that stayed inside on close.
        inside = a & ~stop_close & ~tgt_close
        if use_bridge and inside.any():
            v_eff = np.maximum(step_var[:, tau] * intraday_share, 1e-14)
            xp, xn = x_prev, x_new
            with np.errstate(over="ignore", under="ignore"):
                p_u = np.exp(-2.0 * np.maximum(b_u - xp, 0.0)
                             * np.maximum(b_u - xn, 0.0) / v_eff)
                p_l = np.exp(-2.0 * np.maximum(xp - b_l, 0.0)
                             * np.maximum(xn - b_l, 0.0) / v_eff)
            u1 = rng.random(n_paths)
            u2 = rng.random(n_paths)
            touch_u = inside & (u1 < np.clip(p_u, 0.0, 1.0))
            touch_l = inside & (u2 < np.clip(p_l, 0.0, 1.0))
            # Both touched in one day: conservative — stop first.
            stop_bridge = touch_l
            tgt_bridge = touch_u & ~touch_l
        else:
            stop_bridge = np.zeros(n_paths, dtype=bool)
            tgt_bridge = np.zeros(n_paths, dtype=bool)

        stops = stop_close | stop_bridge
        tgts = tgt_close | tgt_bridge
        hit_day[stops] = tau
        hit_type[stops] = -1
        hit_day[tgts] = tau
        hit_type[tgts] = +1
        alive = alive & ~stops & ~tgts
        x_prev = x_new

    won = hit_type == 1
    lost = hit_type == -1
    neither = hit_type == 0

    pnl = np.empty(n_paths)
    pnl[won] = target / entry - 1.0
    pnl[lost] = stop / entry - 1.0
    pnl[neither] = prices[neither, -1] / entry - 1.0

    risk_frac = (entry - stop) / entry
    expectancy_r = float(pnl.mean() / risk_frac) if risk_frac > 0 else float("nan")

    pcts = np.percentile(prices, [5, 25, 50, 75, 95], axis=0)
    return MCResult(
        p_target=float(won.mean()),
        p_stop=float(lost.mean()),
        p_neither=float(neither.mean()),
        expected_return=float(pnl.mean()),
        median_return=float(np.median(pnl)),
        expectancy_per_risk=expectancy_r,
        terminal_prices=prices[:, -1],
        percentile_paths={k: pcts[i] for i, k in enumerate(["p5", "p25", "p50", "p75", "p95"])},
        sample_paths=prices[: min(120, n_paths)],
        n_paths=n_paths,
        horizon=horizon,
        mode=mode,
        bridge=use_bridge,
        intraday_share=float(intraday_share),
    )
