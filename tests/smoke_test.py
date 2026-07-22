"""End-to-end smoke test against live free data.

Run:  python tests/smoke_test.py [TICKER]
Verifies the full pipeline produces internally consistent output.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quant.engine import analyze  # noqa: E402


def check(cond: bool, msg: str, failures: list[str]) -> None:
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        failures.append(msg)


def main() -> int:
    ticker = sys.argv[1] if len(sys.argv) > 1 else "AAPL"
    print(f"Analyzing {ticker} (live yfinance data)…")
    res = analyze(ticker, n_paths=2000)
    f: list[str] = []

    lv, mc = res.levels, res.mc
    print(f"\n{res.ticker} @ ${res.price}  [{res.regime.label}]  verdict: {res.verdict}")
    print(f"  buy [{lv.buy_low}, {lv.buy_high}]  target {lv.target}  stop {lv.stop} "
          f" rr {lv.reward_risk}  horizon {res.horizon_days}d")
    print(f"  P(t)={mc.p_target:.2f} P(s)={mc.p_stop:.2f} P(n)={mc.p_neither:.2f} "
          f" E[r]={mc.expected_return:+.3f}  conviction {res.conviction.total}\n")

    check(res.price > 0, "price positive", f)
    check(lv.stop < lv.buy_low <= lv.buy_high, "stop < buy_low <= buy_high", f)
    check(lv.target > lv.entry, "target above entry", f)
    check(0 < lv.entry, "entry positive", f)
    check(abs(mc.p_target + mc.p_stop + mc.p_neither - 1.0) < 1e-9,
          "MC probabilities sum to 1", f)
    check(0.0 <= res.conviction.total <= 100.0, "conviction in [0, 100]", f)
    check(np.isfinite(res.vol.annual) and 0.0 < res.vol.annual < 3.0,
          "blended vol sane (0-300%)", f)
    check(np.isfinite(res.ou.zscore) and abs(res.ou.zscore) < 10,
          "OU z-score finite and sane", f)
    check(0.0 <= res.sizing.final_fraction <= 0.25, "position size within caps", f)
    check(res.risk.var95_daily > 0, "VaR positive", f)
    check(len(res.to_llm_json()) > 200, "LLM context serializes", f)

    if res.vol.garch:
        check(0.0 < res.vol.garch.persistence < 1.0, "GARCH persistence in (0,1)", f)
    else:
        print("  NOTE  GARCH did not converge — EWMA fallback in use")

    print(f"\n{'ALL CHECKS PASSED' if not f else f'{len(f)} FAILURES: {f}'}")
    return 0 if not f else 1


if __name__ == "__main__":
    raise SystemExit(main())
