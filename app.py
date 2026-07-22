"""Quant Terminal — statistical buy/sell level dashboard.

Run:  streamlit run app.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

import ai_analyst
import charts
from quant.backtest import BacktestResult, run_backtest
from quant.data import DataError
from quant.watchlist import (
    WatchEntry, is_stale, load_watchlist, remove as wl_remove, upsert as wl_upsert,
)
from quant.engine import (
    AnalysisResult, analyze,
    VERDICT_STRONG_BUY, VERDICT_BUY, VERDICT_WAIT, VERDICT_NEUTRAL, VERDICT_AVOID,
)

st.set_page_config(page_title="Quant Terminal", page_icon="◆", layout="wide")

# ------------------------------------------------------------------ theme --
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;500;600&family=Fira+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] { font-family: 'Fira Sans', sans-serif; }
h1, h2, h3, code, .metric-value { font-family: 'Fira Code', monospace; }

.stApp { background: #0A0E17; }
section[data-testid="stSidebar"] { background: #0D1320; border-right: 1px solid #1C2434; }

div[data-testid="stMetric"] {
  background: #101623; border: 1px solid #1C2434; border-radius: 10px;
  padding: 14px 16px;
}
div[data-testid="stMetric"] label { color: #64748B !important; font-size: 0.75rem;
  text-transform: uppercase; letter-spacing: 0.08em; }
div[data-testid="stMetricValue"] { font-family: 'Fira Code', monospace; }

.verdict-badge {
  display: inline-block; padding: 6px 18px; border-radius: 8px;
  font-family: 'Fira Code', monospace; font-weight: 600; font-size: 1.0rem;
  letter-spacing: 0.05em;
}
.v-strongbuy { background: rgba(16,185,129,0.18); color: #10B981; border: 1px solid #10B981; }
.v-buy       { background: rgba(16,185,129,0.12); color: #34D399; border: 1px solid #34D399; }
.v-wait      { background: rgba(245,158,11,0.14); color: #F59E0B; border: 1px solid #F59E0B; }
.v-neutral   { background: rgba(100,116,139,0.14); color: #94A3B8; border: 1px solid #64748B; }
.v-avoid     { background: rgba(239,68,68,0.14); color: #EF4444; border: 1px solid #EF4444; }

.smallnote { color: #64748B; font-size: 0.8rem; }
</style>
""", unsafe_allow_html=True)

_BADGE_CLASS = {
    VERDICT_STRONG_BUY: "v-strongbuy", VERDICT_BUY: "v-buy",
    VERDICT_WAIT: "v-wait", VERDICT_NEUTRAL: "v-neutral", VERDICT_AVOID: "v-avoid",
}

# ---------------------------------------------------------------- sidebar --
with st.sidebar:
    st.markdown("## ◆ Quant Terminal")
    st.caption("Statistical levels from free daily data. Educational tool — not investment advice.")

    tickers_raw = st.text_input("Tickers (comma-separated)", value="AAPL, MSFT, NVDA")
    capital = st.number_input("Capital ($)", min_value=100.0, value=10_000.0, step=500.0)
    rf = st.number_input("Risk-free rate (annual)", min_value=0.0, max_value=0.15,
                         value=0.04, step=0.005, format="%.3f")
    horizon_override = st.number_input(
        "Horizon override (trading days, 0 = auto)", min_value=0, max_value=120, value=0,
        help="Auto: 2x the mean-reversion half-life (clamped 10-60d), or 40d for trends.")
    n_paths = st.select_slider("Monte Carlo paths", options=[2000, 4000, 8000, 16000],
                               value=4000)

    st.divider()
    st.markdown("#### AI Analyst (Anthropic API)")
    api_key = st.text_input("API key", type="password",
                            help="Or set ANTHROPIC_API_KEY in your environment.")
    model = st.selectbox("Model", ai_analyst.MODEL_OPTIONS, index=0)

    run = st.button("Analyze", type="primary", use_container_width=True)

tickers = list(dict.fromkeys(t.strip().upper() for t in tickers_raw.split(",") if t.strip()))


# ---------------------------------------------------------------- caching --
@st.cache_data(ttl=900, show_spinner=False)
def cached_analyze(ticker: str, capital: float, rf: float,
                   horizon: int, n_paths: int) -> AnalysisResult:
    return analyze(ticker, capital=capital, rf_annual=rf,
                   horizon_override=horizon or None, n_paths=n_paths)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_backtest(ticker: str, as_of: str, _df) -> BacktestResult:
    # _df is excluded from the cache key (leading underscore); ticker+as_of
    # uniquely identify the dataset, so no re-download is ever needed.
    return run_backtest(_df, ticker=ticker)


# ----------------------------------------------------------------- render --
def render_ticker(res: AnalysisResult) -> None:
    lv, mc, rk, sz = res.levels, res.mc, res.risk, res.sizing

    left, right = st.columns([3, 1])
    with left:
        st.markdown(
            f"### {res.ticker} &nbsp; <span style='font-family:Fira Code'>${res.price:,.2f}</span>"
            f" &nbsp;<span class='smallnote'>as of {res.as_of} · {res.horizon_days}d horizon · "
            f"regime: {res.regime.label.replace('_',' ')}</span>",
            unsafe_allow_html=True)
    with right:
        st.markdown(f"<div style='text-align:right;padding-top:6px'>"
                    f"<span class='verdict-badge {_BADGE_CLASS[res.verdict]}'>{res.verdict}</span></div>",
                    unsafe_allow_html=True)
        if st.button(f"☆ Watch {res.ticker}", key=f"wl_{res.ticker}",
                     help="Save these levels; `python alerts.py` (or a cron job) "
                          "notifies you when price enters the zone, breaks the "
                          "stop, or the levels go stale."):
            wl_upsert(WatchEntry(
                ticker=res.ticker, saved_on=res.as_of, price_at_save=res.price,
                buy_low=res.levels.buy_low, buy_high=res.levels.buy_high,
                target=res.levels.target, stop=res.levels.stop,
                horizon_days=res.horizon_days, verdict=res.verdict,
                regime=res.regime.label))
            st.toast(f"{res.ticker} saved to the watchlist")

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Buy zone", f"{lv.buy_low:,.2f} – {lv.buy_high:,.2f}")
    c2.metric("Target", f"${lv.target:,.2f}",
              f"{lv.target / res.price - 1:+.1%} vs spot")
    c3.metric("Stop", f"${lv.stop:,.2f}",
              f"{lv.stop / res.price - 1:+.1%} vs spot", delta_color="inverse")
    c4.metric("Reward / Risk", f"{lv.reward_risk:.2f}")
    c5.metric("P(target first)", f"{mc.p_target:.0%}",
              f"{mc.expected_return:+.1%} exp. return")
    c6.metric("Conviction", f"{res.conviction.total:.0f}/100")

    s1, s2, s3, s4, s5, s6 = st.columns(6)
    s1.metric("Position size", f"{sz.final_fraction:.1%}",
              help=f"Binding constraint: {sz.binding}")
    s2.metric("Shares @ entry", f"{sz.shares:,}", f"${sz.dollars:,.0f}")
    s3.metric("Blended vol (ann.)", f"{res.vol.annual:.0%}")
    s4.metric("OU z-score", f"{res.ou.zscore:+.2f}",
              help="Standard deviations below/above the fair-value anchor")
    hl = res.ou.half_life_days
    s5.metric("Half-life", f"{hl:.0f}d" if np.isfinite(hl) else "∞",
              help="Days for half a dislocation to decay (AR(1) fit)")
    s6.metric("Sharpe (5y)", f"{rk.sharpe:.2f}")

    # Event & options intel strip
    if res.earnings is not None or res.iv is not None:
        e1, e2, e3, e4 = st.columns(4)
        if res.earnings is not None and res.earnings.next_date:
            flag = "⚠ inside horizon" if res.earnings.within_horizon else "outside horizon"
            e1.metric("Next earnings", res.earnings.next_date,
                      f"~{res.earnings.trading_days_until} trading days · {flag}",
                      delta_color="inverse" if res.earnings.within_horizon else "off")
            if res.earnings.avg_abs_move is not None:
                e2.metric("Typical earnings move", f"±{res.earnings.avg_abs_move:.1%}",
                          f"worst {res.earnings.worst_move:+.1%} "
                          f"({res.earnings.n_past_events} prints)", delta_color="off")
        if res.iv is not None:
            e3.metric(f"ATM IV ({res.iv.dte}d)", f"{res.iv.atm_iv:.0%}",
                      f"{100*res.iv.gap:+.0f} vol pts vs model",
                      delta_color="inverse" if res.iv.gap > 0.08 else "off")
            e4.metric("Model vol forecast", f"{res.iv.model_vol:.0%}")
            st.caption(f"◈ {res.iv.interpretation}")

    with st.expander("Why this verdict?", expanded=False):
        for r_ in res.verdict_reasons:
            st.markdown(f"- {r_}")
        st.markdown(f"**Regime:** {res.regime.description}")

    st.plotly_chart(charts.price_chart(res), use_container_width=True,
                    key=f"price_{res.ticker}")

    mc_col, dist_col = st.columns(2)
    with mc_col:
        st.plotly_chart(charts.mc_fan_chart(res), use_container_width=True,
                        key=f"fan_{res.ticker}")
    with dist_col:
        st.plotly_chart(charts.mc_distribution(res), use_container_width=True,
                        key=f"dist_{res.ticker}")

    vol_col, conv_col = st.columns(2)
    with vol_col:
        st.plotly_chart(charts.vol_chart(res), use_container_width=True,
                        key=f"vol_{res.ticker}")
    with conv_col:
        st.plotly_chart(charts.conviction_bars(res), use_container_width=True,
                        key=f"conv_{res.ticker}")
        st.markdown(
            f"<p class='smallnote'>Momentum 12-1: "
            f"{res.momentum.mom_12_1:+.1%} · RSI(14): {res.momentum.rsi14:.0f} · "
            f"VaR95 1d: {rk.var95_daily:.1%} (Cornish-Fisher {rk.cf_var95_daily:.1%}) · "
            f"Max DD: {rk.max_drawdown:.0%} · Skew {rk.skew:+.2f} · "
            f"Beta {rk.beta:.2f}</p>" if rk.beta is not None else
            f"<p class='smallnote'>Momentum 12-1: {res.momentum.mom_12_1:+.1%} · "
            f"RSI(14): {res.momentum.rsi14:.0f} · VaR95 1d: {rk.var95_daily:.1%} · "
            f"Max DD: {rk.max_drawdown:.0%}</p>",
            unsafe_allow_html=True)

    # ------------------------------------------------------------- levels --
    with st.expander("Level rationale (the actual math behind each number)"):
        for k in ("entry", "target", "stop"):
            if k in lv.rationale:
                st.markdown(f"**{k.title()}** — {lv.rationale[k]}")
        st.markdown(
            f"**Volume nodes:** nearest support "
            f"{f'${lv.support:,.2f}' if lv.support else 'n/a'} · nearest resistance "
            f"{f'${lv.resistance:,.2f}' if lv.resistance else 'n/a'} "
            f"(from a volume-weighted KDE over the last year of trading).")
        st.markdown(
            f"**Model diagnostics:** OU φ={res.ou.phi:.3f}, ADF p-value "
            f"{res.ou.adf_pvalue:.3f} "
            f"({'residual is solidly stationary' if res.ou.adf_pvalue < 0.05 else 'stationarity is weak — treat the z-score with caution'}) · "
            f"Hurst {res.regime.hurst:.2f} · GARCH persistence "
            f"{res.vol.garch.persistence:.3f}" if res.vol.garch else
            f"**Model diagnostics:** OU φ={res.ou.phi:.3f}, ADF p "
            f"{res.ou.adf_pvalue:.3f} · Hurst {res.regime.hurst:.2f} · "
            f"GARCH did not converge (EWMA/Yang-Zhang blend used).")

    # --------------------------------------------------------- backtest --
    with st.expander("Walk-forward backtest — do these rules actually work on this stock?"):
        st.caption(
            "Replays the exact production signal rules bar-by-bar with no lookahead: "
            "signal on close → entry at next open, stop checked before target, gaps "
            "fill at the open, 5bp costs per side. The Monte Carlo gate is live-only; "
            "this validates the levels it is built on.")
        if st.button(f"Run backtest for {res.ticker}", key=f"bt_{res.ticker}"):
            with st.spinner("Walking forward through history…"):
                try:
                    st.session_state[f"btres_{res.ticker}"] = cached_backtest(
                        res.ticker, res.as_of, res.df)
                except ValueError as e:
                    st.warning(str(e))
        bt = st.session_state.get(f"btres_{res.ticker}")
        if bt is not None:
            b1, b2, b3, b4, b5, b6 = st.columns(6)
            b1.metric("Trades", bt.n_trades)
            hit = f"{bt.hit_rate:.0%}" if np.isfinite(bt.hit_rate) else "n/a"
            b2.metric("Hit rate", hit,
                      help=f"95% Wilson CI: {bt.hit_rate_ci[0]:.0%}–{bt.hit_rate_ci[1]:.0%} "
                           "(target exits among decided trades)")
            b3.metric("Expectancy", f"{bt.expectancy_r:+.2f}R",
                      help="Mean profit per trade in risk units (1R = entry→stop)")
            pf = f"{bt.profit_factor:.2f}" if np.isfinite(bt.profit_factor) else "∞"
            b4.metric("Profit factor", pf)
            b5.metric("Strategy CAGR", f"{bt.strat_cagr:+.1%}",
                      f"{bt.strat_cagr - bt.bh_cagr:+.1%} vs buy-hold")
            b6.metric("Max drawdown", f"{bt.strat_max_dd:.0%}",
                      f"buy-hold {bt.bh_max_dd:.0%}", delta_color="off")
            for note in bt.notes:
                st.caption(f"⚠ {note}")

            bc1, bc2 = st.columns(2)
            with bc1:
                st.plotly_chart(charts.backtest_equity(bt), use_container_width=True,
                                key=f"bteq_{res.ticker}")
            with bc2:
                st.plotly_chart(charts.backtest_r_histogram(bt), use_container_width=True,
                                key=f"btr_{res.ticker}")

            if bt.trades:
                st.dataframe(pd.DataFrame([{
                    "Entry": tr.entry_date, "Exit": tr.exit_date,
                    "In": f"${tr.entry:,.2f}", "Out": f"${tr.exit:,.2f}",
                    "Reason": tr.exit_reason, "Regime": tr.regime_at_entry.replace("_", " "),
                    "P&L": f"{tr.pnl_pct:+.1%}", "R": round(tr.r_multiple, 2),
                } for tr in bt.trades]), use_container_width=True, hide_index=True)

    # -------------------------------------------------------- AI analyst --
    with st.expander("⬥ AI Analyst report (Claude)"):
        st.caption("Sends only the computed metrics (JSON below) to the Anthropic API — no raw price data.")
        if st.button(f"Generate report for {res.ticker}", key=f"ai_{res.ticker}"):
            try:
                st.write_stream(ai_analyst.stream_report(
                    res.to_llm_context(), api_key=api_key or None, model=model))
            except ai_analyst.AnalystError as e:
                st.error(str(e))
        with st.popover("View the JSON contract sent to Claude"):
            st.code(res.to_llm_json(), language="json")

    # -------------------------------------------------- news check agent --
    with st.expander('⬥ News check — is it cheap for a reason? (Claude + web search)',
                     expanded=False):
        st.caption(
            "The models are price-only; their blind spot is a dislocation with a "
            "fundamental cause. Claude searches ~30 days of news and rules "
            "CLEAR / CAUTION / RED FLAG. Uses web search (a few cents per check).")
        if res.verdict in (VERDICT_STRONG_BUY, VERDICT_BUY):
            st.warning("The model shows a BUY-zone verdict — run this check before acting on it.")
        if st.button(f"Run news check for {res.ticker}", key=f"news_{res.ticker}"):
            try:
                st.write_stream(ai_analyst.stream_news_check(
                    res.ticker, res.to_llm_context(),
                    api_key=api_key or None, model=model))
            except ai_analyst.AnalystError as e:
                st.error(str(e))


# ------------------------------------------------------------------- main --
st.markdown("# Quant Terminal")
st.caption(
    "Regime detection → OU mean-reversion → GARCH/Yang-Zhang vol → KDE volume profile "
    "→ block-bootstrap Monte Carlo → fractional-Kelly sizing. Free daily data (yfinance).")

# Watchlist panel
wl = load_watchlist()
if wl:
    with st.expander(f"☆ Watchlist ({len(wl)})", expanded=False):
        st.caption("Saved levels. Run `python alerts.py` (or schedule it with cron) "
                   "for macOS notifications when a zone/stop/target is touched.")
        for e in sorted(wl, key=lambda x: x.ticker):
            c1, c2, c3, c4, c5, c6 = st.columns([1, 2, 1.4, 1.4, 1.6, 0.8])
            stale = is_stale(e)
            c1.markdown(f"**{e.ticker}**" + (" ⏳" if stale else ""))
            c2.markdown(f"<span class='smallnote'>zone {e.buy_low:,.2f}–{e.buy_high:,.2f}</span>",
                        unsafe_allow_html=True)
            c3.markdown(f"<span class='smallnote'>tgt {e.target:,.2f}</span>",
                        unsafe_allow_html=True)
            c4.markdown(f"<span class='smallnote'>stop {e.stop:,.2f}</span>",
                        unsafe_allow_html=True)
            c5.markdown(f"<span class='smallnote'>{'STALE — re-analyze' if stale else e.verdict}"
                        f" · {e.saved_on}</span>", unsafe_allow_html=True)
            if c6.button("✕", key=f"wlrm_{e.ticker}", help=f"Remove {e.ticker}"):
                wl_remove(e.ticker)
                st.rerun()

if not run and "results" not in st.session_state:
    st.info("Enter tickers in the sidebar and press **Analyze**.")
    st.stop()

if run:
    results: list[AnalysisResult] = []
    errors: list[str] = []
    progress = st.progress(0.0, text="Fetching data…")
    for i, t in enumerate(tickers):
        progress.progress((i + 0.5) / max(len(tickers), 1), text=f"Analyzing {t}…")
        try:
            results.append(cached_analyze(t, capital, rf, int(horizon_override), int(n_paths)))
        except DataError as e:
            errors.append(str(e))
        except Exception as e:  # keep one bad ticker from killing the run
            errors.append(f"{t}: unexpected error — {e}")
    progress.empty()
    st.session_state["results"] = results
    st.session_state["errors"] = errors

results = st.session_state.get("results", [])
for err in st.session_state.get("errors", []):
    st.warning(err)

if not results:
    st.stop()

# Comparison table when multiple tickers
if len(results) > 1:
    rows = [{
        "Ticker": r.ticker, "Price": f"${r.price:,.2f}", "Verdict": r.verdict,
        "Regime": r.regime.label.replace("_", " "),
        "Buy zone": f"{r.levels.buy_low:,.2f}–{r.levels.buy_high:,.2f}",
        "Target": f"${r.levels.target:,.2f}", "Stop": f"${r.levels.stop:,.2f}",
        "R/R": r.levels.reward_risk, "P(target)": f"{r.mc.p_target:.0%}",
        "Conviction": r.conviction.total,
        "Size": f"{r.sizing.final_fraction:.1%}",
    } for r in results]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.divider()

tabs = st.tabs([r.ticker for r in results])
for tab, res in zip(tabs, results):
    with tab:
        render_ticker(res)

st.divider()
st.markdown(
    "<p class='smallnote'>All figures are statistical estimates from free daily "
    "data (yfinance) and carry substantial estimation error. Expected returns are "
    "shrunk 75% toward zero on purpose. Nothing here is investment advice; markets "
    "can and will do things a 5-year daily sample never showed. "
    "Methodology details are in the README.</p>", unsafe_allow_html=True)
