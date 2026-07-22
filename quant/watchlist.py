"""Watchlist persistence and alert evaluation.

The dashboard computes WHERE to act; this module watches for WHEN. Saved
levels are a snapshot of a statistical model, so they expire: the OU anchor
drifts, volatility regimes shift. Entries go stale after their trade horizon
(or 15 trading days, whichever is shorter is too aggressive — we use the
horizon itself, capped at 30) and the alert engine says so instead of firing
on dead levels.

`evaluate()` is a pure function of (entries, prices, today) so the alert
logic is fully testable offline — the flaky part (fetching prices) stays in
alerts.py at the edge.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path

WATCHLIST_PATH = Path(__file__).resolve().parents[1] / "watchlist.json"

ALERT_ENTERED_ZONE = "ENTERED BUY ZONE"
ALERT_BELOW_STOP = "BROKE BELOW STOP"
ALERT_HIT_TARGET = "REACHED TARGET"
ALERT_STALE = "LEVELS STALE"


@dataclass
class WatchEntry:
    ticker: str
    saved_on: str          # ISO date the levels were computed
    price_at_save: float
    buy_low: float
    buy_high: float
    target: float
    stop: float
    horizon_days: int
    verdict: str
    regime: str


@dataclass
class Alert:
    ticker: str
    kind: str
    message: str
    price: float | None


def load_watchlist(path: Path = WATCHLIST_PATH) -> list[WatchEntry]:
    if not path.exists():
        return []
    try:
        raw = json.loads(path.read_text())
        return [WatchEntry(**e) for e in raw]
    except (json.JSONDecodeError, TypeError, KeyError):
        return []  # corrupted file: start clean rather than crash the app


def save_watchlist(entries: list[WatchEntry], path: Path = WATCHLIST_PATH) -> None:
    path.write_text(json.dumps([asdict(e) for e in entries], indent=2))


def upsert(entry: WatchEntry, path: Path = WATCHLIST_PATH) -> list[WatchEntry]:
    entries = [e for e in load_watchlist(path) if e.ticker != entry.ticker]
    entries.append(entry)
    save_watchlist(entries, path)
    return entries


def remove(ticker: str, path: Path = WATCHLIST_PATH) -> list[WatchEntry]:
    entries = [e for e in load_watchlist(path) if e.ticker != ticker.upper()]
    save_watchlist(entries, path)
    return entries


def _age_trading_days(saved_on: str, today: date) -> int:
    """Approximate trading days elapsed (calendar * 5/7)."""
    saved = datetime.fromisoformat(saved_on).date()
    return max(int(round((today - saved).days * 5 / 7)), 0)


def is_stale(entry: WatchEntry, today: date | None = None) -> bool:
    today = today or date.today()
    max_age = min(max(entry.horizon_days, 10), 30)
    return _age_trading_days(entry.saved_on, today) > max_age


def evaluate(
    entries: list[WatchEntry],
    prices: dict[str, float | None],
    today: date | None = None,
) -> list[Alert]:
    """Pure alert logic: given saved levels and current prices, what fires?

    Priority per entry: stop break > target hit > zone entry > staleness.
    A stale entry only reports staleness — its levels are no longer valid,
    so firing a zone alert on them would be worse than silence.
    """
    today = today or date.today()
    alerts: list[Alert] = []
    for e in entries:
        px = prices.get(e.ticker)
        if is_stale(e, today):
            alerts.append(Alert(
                e.ticker, ALERT_STALE,
                f"{e.ticker}: levels from {e.saved_on} have expired "
                f"(horizon {e.horizon_days}d) — re-run the analysis before acting.",
                px))
            continue
        if px is None:
            continue
        if px <= e.stop:
            alerts.append(Alert(
                e.ticker, ALERT_BELOW_STOP,
                f"{e.ticker} at {px:,.2f} broke the {e.stop:,.2f} stop — the "
                "statistical thesis behind these levels is invalidated.",
                px))
        elif px >= e.target:
            alerts.append(Alert(
                e.ticker, ALERT_HIT_TARGET,
                f"{e.ticker} at {px:,.2f} reached the {e.target:,.2f} target "
                f"(saved at {e.price_at_save:,.2f}).",
                px))
        elif e.buy_low <= px <= e.buy_high:
            alerts.append(Alert(
                e.ticker, ALERT_ENTERED_ZONE,
                f"{e.ticker} at {px:,.2f} is inside the buy zone "
                f"[{e.buy_low:,.2f}–{e.buy_high:,.2f}] (target {e.target:,.2f}, "
                f"stop {e.stop:,.2f}). Run the news check before acting.",
                px))
    return alerts
