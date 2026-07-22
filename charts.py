"""Plotly figure builders for the dashboard (dark OLED theme)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from quant.engine import AnalysisResult

BG = "#0A0E17"
PANEL = "#101623"
GRID = "#1C2434"
TEXT = "#D7DEEA"
BLUE = "#3B82F6"
AMBER = "#F59E0B"
GREEN = "#10B981"
RED = "#EF4444"
MUTED = "#64748B"

_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor=PANEL,
    font=dict(family="Fira Sans, sans-serif", color=TEXT, size=12),
    margin=dict(l=10, r=10, t=40, b=10),
    hovermode="x unified",
    legend=dict(orientation="h", y=1.06, x=0, bgcolor="rgba(0,0,0,0)"),
)


def _grid(fig: go.Figure) -> go.Figure:
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def price_chart(res: AnalysisResult, lookback: int = 252) -> go.Figure:
    d = res.df.tail(lookback)
    lv = res.levels
    fig = go.Figure()

    fig.add_trace(go.Candlestick(
        x=d.index, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"],
        name=res.ticker, increasing_line_color=GREEN, decreasing_line_color=RED,
        increasing_fillcolor="rgba(16,185,129,0.7)",
        decreasing_fillcolor="rgba(239,68,68,0.7)",
    ))

    anchor = res.ou.anchor.tail(lookback)
    fig.add_trace(go.Scatter(x=anchor.index, y=anchor, name="OU anchor (fair value)",
                             line=dict(color=BLUE, width=1.6, dash="dot")))
    ema20 = d["Close"].ewm(span=20, adjust=False).mean()
    fig.add_trace(go.Scatter(x=d.index, y=ema20, name="EMA 20",
                             line=dict(color=MUTED, width=1)))

    # Volume profile as horizontal bars on a secondary x-axis
    if lv.nodes:
        node_prices = [n.price for n in lv.nodes]
        node_str = [n.strength for n in lv.nodes]
        fig.add_trace(go.Bar(
            x=node_str, y=node_prices, orientation="h", xaxis="x2",
            name="Volume nodes", marker=dict(color="rgba(59,130,246,0.30)"),
            width=(d["Close"].max() - d["Close"].min()) * 0.012,
            hovertemplate="HVN %{y:$.2f}<extra></extra>",
        ))

    # Levels
    fig.add_hrect(y0=lv.buy_low, y1=lv.buy_high, fillcolor="rgba(16,185,129,0.12)",
                  line_width=0, annotation_text="BUY ZONE",
                  annotation_font_color=GREEN, annotation_position="inside left")
    fig.add_hline(y=lv.target, line=dict(color=AMBER, width=1.5, dash="dash"),
                  annotation_text=f"TARGET {lv.target:,.2f}",
                  annotation_font_color=AMBER, annotation_position="right")
    fig.add_hline(y=lv.stop, line=dict(color=RED, width=1.5, dash="dash"),
                  annotation_text=f"STOP {lv.stop:,.2f}",
                  annotation_font_color=RED, annotation_position="right")

    fig.update_layout(
        **_LAYOUT, height=520,
        title=dict(text=f"{res.ticker} — price, statistical levels, volume profile",
                   font=dict(size=15)),
        xaxis=dict(rangeslider=dict(visible=False), gridcolor=GRID),
        xaxis2=dict(overlaying="x", side="top", range=[0, 8], visible=False),
        yaxis=dict(gridcolor=GRID, tickprefix="$"),
        showlegend=True,
    )
    return fig


def mc_fan_chart(res: AnalysisResult) -> go.Figure:
    mc, lv = res.mc, res.levels
    x = np.arange(1, mc.horizon + 1)
    p = mc.percentile_paths
    fig = go.Figure()

    for path in mc.sample_paths[:60]:
        fig.add_trace(go.Scatter(x=x, y=path, mode="lines", showlegend=False,
                                 line=dict(color="rgba(100,116,139,0.10)", width=1),
                                 hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=p["p95"], name="5–95% band", mode="lines",
                             line=dict(color="rgba(59,130,246,0.0)")))
    fig.add_trace(go.Scatter(x=x, y=p["p5"], mode="lines", showlegend=False,
                             fill="tonexty", fillcolor="rgba(59,130,246,0.15)",
                             line=dict(color="rgba(59,130,246,0.0)")))
    fig.add_trace(go.Scatter(x=x, y=p["p75"], name="25–75% band", mode="lines",
                             line=dict(color="rgba(59,130,246,0.0)")))
    fig.add_trace(go.Scatter(x=x, y=p["p25"], mode="lines", showlegend=False,
                             fill="tonexty", fillcolor="rgba(59,130,246,0.30)",
                             line=dict(color="rgba(59,130,246,0.0)")))
    fig.add_trace(go.Scatter(x=x, y=p["p50"], name="Median path",
                             line=dict(color=BLUE, width=2)))

    fig.add_hline(y=lv.target, line=dict(color=AMBER, dash="dash", width=1.5),
                  annotation_text="target", annotation_font_color=AMBER)
    fig.add_hline(y=lv.stop, line=dict(color=RED, dash="dash", width=1.5),
                  annotation_text="stop", annotation_font_color=RED)
    fig.add_hline(y=lv.entry, line=dict(color=TEXT, width=1),
                  annotation_text="entry", annotation_font_color=TEXT)

    method = ("vol-conditioned FHS paths" if mc.mode == "fhs"
              else "bootstrap paths")
    fig.update_layout(**_LAYOUT, height=420,
                      title=dict(text=f"{mc.n_paths:,} {method} from entry "
                                      f"(${lv.entry:,.2f}), {mc.horizon} trading days"
                                      + (" · intraday-touch corrected" if mc.bridge else ""),
                                 font=dict(size=15)),
                      yaxis=dict(tickprefix="$"),
                      xaxis=dict(title="trading days ahead"))
    return _grid(fig)


def mc_distribution(res: AnalysisResult) -> go.Figure:
    mc, lv = res.mc, res.levels
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=mc.terminal_prices, nbinsx=80, name="terminal price",
        marker=dict(color="rgba(59,130,246,0.55)"),
    ))
    fig.add_vline(x=lv.entry, line=dict(color=TEXT, width=1),
                  annotation_text="entry", annotation_font_color=TEXT)
    fig.add_vline(x=lv.target, line=dict(color=AMBER, dash="dash"),
                  annotation_text="target", annotation_font_color=AMBER)
    fig.add_vline(x=lv.stop, line=dict(color=RED, dash="dash"),
                  annotation_text="stop", annotation_font_color=RED)
    fig.update_layout(**_LAYOUT, height=420,
                      title=dict(text="Terminal price distribution (fat tails preserved "
                                      "by block bootstrap)", font=dict(size=15)),
                      xaxis=dict(tickprefix="$"), showlegend=False)
    return _grid(fig)


def vol_chart(res: AnalysisResult) -> go.Figure:
    from quant.volatility import ewma_vol_series, garch_forecast_path, TRADING_DAYS

    rets = res.returns
    ewma = ewma_vol_series(rets).tail(252) * np.sqrt(TRADING_DAYS)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ewma.index, y=100 * ewma, name="EWMA realized vol",
                             line=dict(color=BLUE, width=1.6)))

    if res.vol.garch is not None:
        g = res.vol.garch
        fpath = garch_forecast_path(g, res.horizon_days)
        future_x = pd.bdate_range(ewma.index[-1], periods=res.horizon_days + 1)[1:]
        fig.add_trace(go.Scatter(x=future_x, y=100 * fpath, name="GARCH(1,1) forecast",
                                 line=dict(color=AMBER, width=2, dash="dash")))
        fig.add_hline(y=100 * g.long_run_vol_annual,
                      line=dict(color=MUTED, dash="dot"),
                      annotation_text=f"long-run {100*g.long_run_vol_annual:.0f}%",
                      annotation_font_color=MUTED)

    fig.update_layout(**_LAYOUT, height=380,
                      title=dict(text="Annualized volatility: realized vs GARCH forecast",
                                 font=dict(size=15)),
                      yaxis=dict(ticksuffix="%"))
    return _grid(fig)


def backtest_equity(bt) -> go.Figure:
    """Strategy vs buy-and-hold equity, both normalized to 1 at the start."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=bt.bh_equity.index, y=bt.bh_equity,
                             name="Buy & hold", line=dict(color=MUTED, width=1.4)))
    fig.add_trace(go.Scatter(x=bt.equity.index, y=bt.equity,
                             name="Signal rules", line=dict(color=BLUE, width=2)))
    for tr in bt.trades:
        color = GREEN if tr.pnl_pct > 0 else RED
        fig.add_vline(x=tr.entry_date, line=dict(color=color, width=0.5, dash="dot"),
                      opacity=0.35)
    fig.update_layout(**_LAYOUT, height=380,
                      title=dict(text=f"Walk-forward equity — {bt.n_trades} trades, "
                                      f"{bt.exposure:.0%} time in market", font=dict(size=15)),
                      yaxis=dict(title="growth of $1"))
    return _grid(fig)


def backtest_r_histogram(bt) -> go.Figure:
    rs = [tr.r_multiple for tr in bt.trades]
    colors = [GREEN if r > 0 else RED for r in rs]
    fig = go.Figure(go.Bar(x=list(range(1, len(rs) + 1)), y=rs, marker_color=colors,
                           hovertemplate="trade %{x}: %{y:.2f}R<extra></extra>"))
    fig.add_hline(y=0, line=dict(color=TEXT, width=1))
    fig.update_layout(**_LAYOUT, height=380,
                      title=dict(text="Per-trade outcome in R-multiples "
                                      "(1R = entry-to-stop risk)", font=dict(size=15)),
                      xaxis=dict(title="trade #"), yaxis=dict(title="R"),
                      showlegend=False)
    return _grid(fig)


def conviction_bars(res: AnalysisResult) -> go.Figure:
    c = res.conviction
    labels = {"mc_edge": "Monte Carlo edge", "valuation": "Valuation (z-score)",
              "momentum": "Momentum", "regime": "Regime alignment", "risk": "Risk quality"}
    keys = list(c.components.keys())
    vals = [c.components[k] for k in keys]
    weights = [f"w={c.weights[k]:.0%}" for k in keys]
    colors = [GREEN if v >= 60 else AMBER if v >= 40 else RED for v in vals]

    fig = go.Figure(go.Bar(
        x=vals, y=[f"{labels[k]}  ({w})" for k, w in zip(keys, weights)],
        orientation="h", marker_color=colors, text=[f"{v:.0f}" for v in vals],
        textposition="outside",
    ))
    fig.update_layout(**_LAYOUT, height=300,
                      title=dict(text=f"Conviction {c.total:.0f}/100 — component breakdown",
                                 font=dict(size=15)),
                      xaxis=dict(range=[0, 108]), showlegend=False)
    return _grid(fig)
