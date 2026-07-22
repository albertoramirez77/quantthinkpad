"""Watchlist alert checker — run manually or on a schedule.

    python alerts.py            # check now, notify + print
    python alerts.py --quiet    # cron mode: only output when something fires

Schedule it (macOS, every 30 min during market hours):
    crontab -e
    */30 14-21 * * 1-5 cd /path/to/quant-dashboard && /usr/bin/env python3 alerts.py --quiet

Notifications use native macOS banners (osascript) — no accounts, no tokens.
Price fetches are the lightest yfinance call available (fast_info, one
request per ticker) so a watchlist of 10 names stays far under rate limits.
"""

from __future__ import annotations

import subprocess
import sys

import yfinance as yf

from quant.watchlist import Alert, evaluate, load_watchlist, ALERT_STALE


def fetch_price(ticker: str) -> float | None:
    try:
        px = yf.Ticker(ticker).fast_info.last_price
        return float(px) if px and px > 0 else None
    except Exception:
        try:
            h = yf.Ticker(ticker).history(period="1d")
            return float(h["Close"].iloc[-1]) if len(h) else None
        except Exception:
            return None


def notify_macos(title: str, message: str) -> None:
    try:
        safe_t = title.replace('"', "'")
        safe_m = message.replace('"', "'")
        subprocess.run(
            ["osascript", "-e",
             f'display notification "{safe_m}" with title "{safe_t}" sound name "Glass"'],
            check=False, capture_output=True, timeout=10,
        )
    except Exception:
        pass  # notifications are best-effort; stdout is the record


def main() -> int:
    quiet = "--quiet" in sys.argv
    entries = load_watchlist()
    if not entries:
        if not quiet:
            print("Watchlist is empty — add tickers from the dashboard first.")
        return 0

    prices = {e.ticker: fetch_price(e.ticker) for e in entries}
    alerts: list[Alert] = evaluate(entries, prices)

    if not quiet:
        print(f"Checked {len(entries)} watchlist entries:")
        for e in entries:
            px = prices.get(e.ticker)
            px_s = f"{px:,.2f}" if px is not None else "n/a"
            print(f"  {e.ticker:<6} now {px_s:>10}  zone "
                  f"[{e.buy_low:,.2f}–{e.buy_high:,.2f}]  tgt {e.target:,.2f}  "
                  f"stop {e.stop:,.2f}  (saved {e.saved_on})")
        print()

    if not alerts:
        if not quiet:
            print("No alerts.")
        return 0

    for a in alerts:
        line = f"[{a.kind}] {a.message}"
        print(line)
        if a.kind != ALERT_STALE:  # don't ping the phone for housekeeping
            notify_macos(f"Quant Terminal — {a.ticker} {a.kind}", a.message)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
