# ◆ Quant Terminal

A statistics-first dashboard: type in tickers, get **buy zones, targets, stops,
probabilities, and position sizes** — every number derived from an explicit
statistical model, every model explained below. Free daily data (yfinance).
Anthropic-API-ready by design.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Optional AI analyst: `export ANTHROPIC_API_KEY=sk-ant-...` (or paste the key in
the sidebar).

---

## The pipeline

```
prices ─► regime detection ─► OU mean-reversion fit ─► level engine ─► Monte Carlo ─► sizing
              │                        │                    ▲
              └── vol forecast (GARCH/EWMA/Yang-Zhang) ─────┘
                          volume-profile KDE ───────────────┘
```

### 1. Regime detection — *why it comes first*

The most common failure of retail level tools is applying mean-reversion logic
to a trending stock (catching knives) or trend logic to a range (buying
breakouts that fade). Everything downstream branches on this call, which is
triangulated from three independent measurements:

- **Hurst exponent** (variance-scaling method): H < 0.5 → increments
  anti-correlate (mean-reverting); H > 0.5 → they persist (trending).
- **Trend structure**: price vs 200d SMA, 50d vs 200d, and — crucially — the
  *t-statistic* of a 63-day regression on log price. A slope means nothing
  until it is distinguishable from noise (|t| > 2). A trend call additionally
  requires Hurst ≥ 0.45: OLS t-stats assume iid errors and are inflated on
  autocorrelated series, so a strongly anti-persistent series can flash t > 2
  and still snap back — it must be traded as mean-reverting, not as a trend.
  (This gate was added after a synthetic-OU test caught the classifier
  mislabeling a φ=0.93 reverting series as an uptrend.)
- **Volatility regime**: current EWMA vol percentile vs its own 2-year
  history. Crisis-vol regimes downweight every signal.

### 2. Fair value & the z-score — Ornstein-Uhlenbeck / AR(1)

Log price is decomposed into a slow anchor (50d EMA of log price) plus a
residual, and the residual is fit as AR(1): `x_t = φ·x_{t−1} + ε`. This gives:

- **Half-life** `= −ln2/lnφ` — how many days half a dislocation takes to
  decay. It sets the trade horizon (2× half-life, clamped 10–60d).
- **Stationary σ** — the natural unit of "stretched", giving the **z-score**.
- An **ADF test** on the residual. If it can't reject a unit root, the
  "fair value" is statistically dubious and the UI says so.

**Buy zone** in mean-reversion regimes = 0.75σ–1.5σ *below* the anchor: deep
enough that reversion edge survives costs, shallow enough to actually fill.
In random-walk regimes the band widens to 1.25σ–2σ (a bigger dislocation is
required before any edge exists).

### 3. Volatility — three families, blended

- **EWMA** (RiskMetrics λ=0.94): reactive, robust baseline.
- **Yang-Zhang**: uses full OHLC bars, drift-independent, handles overnight
  gaps — ~7× more efficient than close-to-close, which matters with ~1,250
  daily observations. (Parkinson and Garman-Klass are computed for reference.)
- **GARCH(1,1)** fit by maximum likelihood (own implementation, Nelder-Mead):
  the only genuine *forecast* — it models vol clustering and the mean
  reversion of variance to its long-run level.

Final forecast = 50% GARCH + 30% EWMA + 20% Yang-Zhang. Blending structurally
different estimators is the standard defence against model risk; if GARCH
fails to converge the blend gracefully degrades.

### 4. Support/resistance — volume-profile KDE, not folklore

A Gaussian KDE of the last year's closes, **weighted by volume**, whose local
maxima are high-volume nodes (HVNs): prices where large inventory changed
hands. Empirically price stalls there — that's where anchored positions sit.
Stops get pushed below the nearest HVN support; targets get capped at HVN
resistance.

### 5. Levels

| Regime | Buy zone | Target | Stop |
|---|---|---|---|
| Mean-reverting | anchor − (0.75–1.5)σ | OU anchor (capped at HVN resistance) | 2×ATR below zone bottom |
| Random walk | anchor − (1.25–2)σ | OU anchor | 2×ATR below zone bottom |
| Uptrend | EMA20–EMA50 pullback band | 50%-haircut drift projection, capped at 1.5σ_h | 2.5×ATR below entry / below HVN |
| Downtrend | **AVOID** (hypothetical deep-value band shown for watchlists) | — | — |

ATR multiples are sized so stops sit outside ~99% of one-day noise — a stop
should trigger when the *thesis* fails, not the timing.

### 6. Monte Carlo — filtered historical simulation with intraday barrier correction

GBM assumes normal returns: no fat tails, no vol clustering, no skew — exactly
the features that kill naive stop/target math. But a plain historical
bootstrap has two documented biases of its own, and this engine fixes both:

**Fix 1 — vol-state conditioning (Filtered Historical Simulation,
Barone-Adesi et al.).** A naive bootstrap mixes volatility regimes: paths
starting in a calm market get crisis days spliced in at full size. Instead,
each historical return is standardized by its GARCH conditional vol
(`z = (r−μ)/σ_t` — keeping the real fat tails but stripping the vol level),
the z's are block-bootstrapped (mean 5d, Politis–Romano), and paths are
re-volatilized through the GARCH recursion itself — simulated shocks feed
back into simulated variance, so paths start at **today's** vol, cluster
realistically, and mean-revert to the long-run level at the fitted rate.
*Validated against a known GARCH world: P(target) error 0.02 vs 0.08
unconditional in calm states, 0.018 vs 0.052 in stressed states.* Falls back
to the plain bootstrap when GARCH doesn't converge.

**Fix 2 — Brownian-bridge touch correction.** Checking barriers at closes
only misses intraday touches, biasing P(target) *and* P(stop) low. Between
consecutive closes the bridge touch probability
`exp(−2(b−x₀)(b−x₁)/σ²)` (the standard result from barrier-option pricing)
recovers them — with one refinement: the overnight gap is a jump, not a
path you can get filled inside, so the bridge variance is scaled by the
stock's measured **intraday variance share** (from the Yang-Zhang
decomposition). *Validated against fine-grid simulation: touch-probability
error 0.007 vs 0.047 close-only.* When both barriers register in one day,
the stop is deemed first (conservative, matching the backtester's fills).

**Drift shrinkage:** unchanged — paths get only **25% of historical drift**.
The sample mean return is the noisiest estimate in finance, and no amount of
path realism fixes that.

### 7. Risk & sizing

- Historical **VaR/CVaR 95** plus **Cornish-Fisher** modified VaR (adjusts the
  Gaussian quantile for the sample's skew/kurtosis — a large CF-vs-historical
  gap is itself a tail-risk warning), Sharpe, Sortino, max drawdown, beta.
- **Quarter-Kelly** sizing: `f* = p − (1−p)/RR` from the MC win probability
  and reward/risk, then ×0.25 (full Kelly is famously overaggressive under
  estimation error), then capped by a 10% portfolio-vol budget and a 25%
  hard concentration limit. The binding constraint is displayed.

### 8. Conviction score (0–100, fully decomposed)

| Component | Weight | Source |
|---|---|---|
| Monte Carlo edge | 30% | expectancy in R-multiples |
| Valuation | 20% | OU z-score |
| Momentum | 20% | 12-1 momentum + RSI(14) |
| Regime alignment | 15% | regime label, vol-percentile haircut |
| Risk quality | 15% | CF-VaR gap, max drawdown |

A score you can't decompose is a score you can't trust — the UI shows every
component.

### 9. Event & options intelligence

Two free cross-checks on the price-only models:

- **Earnings awareness**: the bootstrap resamples ordinary days, so it cannot
  price *scheduled* jumps. The dashboard shows the next earnings date, whether
  it falls inside the trade horizon, and the stock's own measured
  earnings-day move distribution — and when the print falls inside the
  horizon it **halves the position size** (desk rule: you have zero
  information edge on a binary event).
- **Implied vol vs model** (~30 DTE ATM, poor-man's straddle from the option
  chain): the options market publishes its own vol forecast. IV far above the
  model = the market is pricing risk the price history can't see — find the
  event before trusting the levels. IV far below = complacency, or the
  model's window is contaminated by a spike traders consider over.

Both are best-effort (retail-grade data, graceful None) and feed the LLM
context for the AI analyst.

### 10. Walk-forward backtester

Every ticker's page has a one-click backtest that replays the **exact
production functions** (`classify_regime`, `fit_ou`, `compute_levels`) on
expanding historical slices — zero drift between what the dashboard shows and
what gets tested. The classic backtest frauds are each closed by construction:

- **No lookahead**: parameters at day *t* use data through the previous close;
  a signal on today's close enters at *tomorrow's open*.
- **Conservative fills**: when a bar touches both stop and target, the stop is
  assumed first; gap-throughs fill at the open, not at your level.
- **Costs**: 5bp per side on every fill. **Frozen levels**: target/stop lock
  at entry, exactly as you'd trade it.
- **Honest small-sample stats**: the hit rate ships with a 95% Wilson
  interval — 7 wins out of 10 trades is *not* "70%".

Two documented speed substitutions (EWMA vol instead of the GARCH blend; ADF
diagnostic skipped) affect no mean-reversion entry or exit. The Monte Carlo
expectancy gate is live-only — it is derived from these levels, so the
backtest validates the foundation it stands on. Reported: hit rate + CI,
expectancy in R-multiples, profit factor, CAGR vs buy-and-hold, max drawdown,
exposure, and the full trade list.

### Verdict rules

`STRONG BUY / BUY` require **all** of: regime ≠ downtrend, positive MC
expectancy, RR ≥ 1.3, P(target) ≥ 45%, and price inside the buy zone.
Price above the zone → `WAIT FOR PULLBACK`. Downtrend → `AVOID`, always.

---

### 11. Watchlist & alerts

The dashboard computes WHERE; the watchlist watches for WHEN. `☆ Watch` on
any ticker saves its levels to `watchlist.json`; then:

```bash
python alerts.py            # check now: prices vs zones, native macOS banners
python alerts.py --quiet    # cron mode — silent unless something fires
# every 30 min during US market hours:
# */30 14-21 * * 1-5 cd /path/to/quant-dashboard && /usr/bin/env python3 alerts.py --quiet
```

Alert priority: stop break (thesis invalidated) > target hit > zone entry.
Saved levels **expire after the trade horizon** — the OU anchor drifts, so
the checker flags stale entries instead of firing on dead levels.

### 12. News check — "cheap for a reason?" (Claude + web search)

The models are price-only; their one structural blind spot is a dislocation
with a fundamental cause. One click has Claude search the last ~30 days of
news (earnings, guidance, downgrades, litigation, exec departures) and rule
**CLEAR / CAUTION / RED FLAG** on whether the weakness is structural or
statistical. The dashboard nudges you to run it before acting on any
BUY-zone verdict.

## Anthropic API integration

`ai_analyst.py` streams a structured second-opinion report (thesis,
metric cross-examination, bull/bear, invalidation triggers) from Claude
(default `claude-opus-4-8`, adaptive thinking, streaming). The contract is
`AnalysisResult.to_llm_context()` — a compact JSON of every model output —
so future automation (alerts, batch scans, agent loops) plugs into the same
interface without touching the math.

## Project layout

```
quant/            the engine (UI-independent, reusable)
  data.py         yfinance fetch + validation
  volatility.py   EWMA · Parkinson · Garman-Klass · Yang-Zhang · GARCH(1,1) MLE
  regime.py       Hurst · trend t-stat · vol percentile → regime
  meanreversion.py OU/AR(1) fit, half-life, z-score, ADF
  levels.py       ATR · volume-profile KDE · entry/target/stop engine
  montecarlo.py   stationary block bootstrap, first-passage
  risk.py         VaR/CVaR/Cornish-Fisher · Kelly sizing
  signals.py      momentum · conviction score
  engine.py       orchestrator + LLM contract
ai_analyst.py     Anthropic API layer
charts.py         Plotly builders (dark theme)
app.py            Streamlit UI
tests/smoke_test.py  end-to-end check on live data
```

## Honest limitations

- Free daily data: no intraday first-passage (close-based checks slightly
  understate both hit probabilities), no fundamentals, ~15min-delayed quotes.
- All parameters carry estimation error; the shrinkage and caps exist because
  of it. A 5-year sample contains at most one regime change.
- **Not investment advice.** This is decision support and an educational tool.
