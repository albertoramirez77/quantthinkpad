"""Anthropic API integration — the AI analyst layer.

Contract: this module consumes the dict produced by
`AnalysisResult.to_llm_context()` and returns a streamed narrative report.
Keeping the interface to a plain dict means any future automation (alerts,
batch scans, an agent loop) can reuse it unchanged.

Model notes (per current Anthropic API docs):
- Default model: claude-opus-4-8.
- Adaptive thinking (`thinking={"type": "adaptive"}`) on models that support
  it; Haiku 4.5 does not, so we omit the parameter there.
- Streaming via client.messages.stream() so long reports render token by
  token in the UI and never hit request timeouts.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator

DEFAULT_MODEL = "claude-opus-4-8"
MODEL_OPTIONS = ["claude-opus-4-8", "claude-sonnet-5", "claude-haiku-4-5"]
_ADAPTIVE_THINKING_MODELS = {"claude-opus-4-8", "claude-sonnet-5"}

SYSTEM_PROMPT = """\
You are a senior buy-side quantitative analyst with 30+ years of experience
reviewing systematic trade signals. You are handed the full JSON output of a
statistical model (regime classification, Ornstein-Uhlenbeck mean-reversion
fit, GARCH/EWMA/Yang-Zhang volatility blend, KDE volume-profile levels, block
bootstrap Monte Carlo, Cornish-Fisher risk stats, fractional-Kelly sizing).

Write a report with exactly these sections, in markdown:

## Thesis
Two or three sentences: what the model sees and whether the setup is coherent.

## Where the numbers agree — and where they don't
Cross-examine the metrics. Flag contradictions (e.g. bullish verdict but
negative skew and high vol percentile; mean-reversion setup with a marginal
ADF p-value; a Kelly size capped by the volatility budget). This is the most
valuable section — be specific and quantitative.

## Bull case / Bear case
Short, punchy, grounded ONLY in the supplied metrics.

## What would change the call
The 2-3 specific observations that would invalidate the setup.

## Bottom line
One sentence. Agree or disagree with the model verdict, and say why.

Rules: base every claim on the supplied JSON — no outside knowledge of the
company, no news, no fundamentals you weren't given. Note that these are
statistical estimates from free daily data, not investment advice.
"""


NEWS_CHECK_PROMPT = """\
You are a forensic risk analyst. A statistical model has flagged a stock as
statistically cheap or in a buy zone. Statistical models are price-only —
their one blind spot is a stock that is cheap FOR A REASON. Your job is to
find that reason if it exists.

Search the web for news about the company from roughly the last 30 days:
earnings results and guidance, analyst downgrades, litigation/regulatory
action, executive departures, customer losses, accounting concerns, sector
shocks. Then write, in markdown:

## What happened recently
Three to six bullets, dated, only material items. Cite what you found.

## Is this dislocation structural or statistical?
The key judgment: does the news explain the price weakness (structural —
the model's mean-reversion assumption is suspect), or is the move ordinary
market noise (statistical — the model's read stands)?

## Verdict
Exactly one of:
- **CLEAR** — no structural red flags found; the statistical signal stands.
- **CAUTION** — something warrants attention (explain in one sentence).
- **RED FLAG** — the dislocation has a fundamental cause; do not treat this
  as a mean-reversion setup (explain in one sentence).

Ground every claim in what you actually found. If searches turn up nothing
material, say so plainly and return CLEAR. This is decision support, not
investment advice."""


class AnalystError(Exception):
    pass


def has_api_key(api_key: str | None = None) -> bool:
    return bool(api_key or os.environ.get("ANTHROPIC_API_KEY"))


def stream_report(
    context: dict,
    api_key: str | None = None,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 4096,
) -> Iterator[str]:
    """Yield the analyst report as text chunks (drop-in for st.write_stream).

    Raises AnalystError with a user-facing message on any failure.
    """
    try:
        import anthropic
    except ImportError as exc:
        raise AnalystError(
            "The `anthropic` package is not installed — run `pip install anthropic`."
        ) from exc

    if not has_api_key(api_key):
        raise AnalystError(
            "No Anthropic API key found. Paste one in the sidebar or set the "
            "ANTHROPIC_API_KEY environment variable."
        )

    client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()

    kwargs: dict = {}
    if model in _ADAPTIVE_THINKING_MODELS:
        kwargs["thinking"] = {"type": "adaptive"}

    user_msg = (
        "Here is the model output for one ticker. Write the analyst report.\n\n"
        f"```json\n{json.dumps(context, indent=2)}\n```"
    )

    try:
        with client.messages.stream(
            model=model,
            max_tokens=max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_msg}],
            **kwargs,
        ) as stream:
            yield from stream.text_stream
    except anthropic.AuthenticationError as exc:
        raise AnalystError("Invalid Anthropic API key.") from exc
    except anthropic.RateLimitError as exc:
        raise AnalystError("Rate limited by the Anthropic API — wait a minute and retry.") from exc
    except anthropic.APIStatusError as exc:
        raise AnalystError(f"Anthropic API error ({exc.status_code}): {exc.message}") from exc
    except anthropic.APIConnectionError as exc:
        raise AnalystError("Could not reach the Anthropic API — check your connection.") from exc


def _web_search_tool(model: str) -> dict:
    # The dynamic-filtering variant needs a current-generation model;
    # Haiku 4.5 only supports the basic variant.
    if model in _ADAPTIVE_THINKING_MODELS:
        return {"type": "web_search_20260209", "name": "web_search", "max_uses": 5}
    return {"type": "web_search_20250305", "name": "web_search", "max_uses": 5}


def stream_news_check(
    ticker: str,
    context: dict,
    api_key: str | None = None,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 3000,
) -> Iterator[str]:
    """The 'cheap for a reason' filter: Claude + web search checks whether
    recent news explains the dislocation before you trust a buy signal.
    Yields text chunks (drop-in for st.write_stream)."""
    try:
        import anthropic
    except ImportError as exc:
        raise AnalystError(
            "The `anthropic` package is not installed — run `pip install anthropic`."
        ) from exc

    if not has_api_key(api_key):
        raise AnalystError(
            "No Anthropic API key found. Paste one in the sidebar or set the "
            "ANTHROPIC_API_KEY environment variable."
        )

    client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()

    kwargs: dict = {}
    if model in _ADAPTIVE_THINKING_MODELS:
        kwargs["thinking"] = {"type": "adaptive"}

    lv = context.get("levels", {})
    user_msg = (
        f"Ticker: {ticker}. The model's verdict is {context.get('verdict')!r} "
        f"with buy zone {lv.get('buy_zone')}, current price {context.get('price')}, "
        f"regime {context.get('regime', {}).get('label')}. "
        "Run the news check now."
    )
    messages: list[dict] = [{"role": "user", "content": user_msg}]

    try:
        # Server tools can pause after their internal iteration limit
        # (stop_reason == 'pause_turn'); re-send to let the API resume.
        for _ in range(3):
            with client.messages.stream(
                model=model,
                max_tokens=max_tokens,
                system=NEWS_CHECK_PROMPT,
                tools=[_web_search_tool(model)],
                messages=messages,
                **kwargs,
            ) as stream:
                yield from stream.text_stream
                final = stream.get_final_message()
            if final.stop_reason != "pause_turn":
                break
            messages = [
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": final.content},
            ]
    except anthropic.AuthenticationError as exc:
        raise AnalystError("Invalid Anthropic API key.") from exc
    except anthropic.RateLimitError as exc:
        raise AnalystError("Rate limited by the Anthropic API — wait a minute and retry.") from exc
    except anthropic.APIStatusError as exc:
        raise AnalystError(f"Anthropic API error ({exc.status_code}): {exc.message}") from exc
    except anthropic.APIConnectionError as exc:
        raise AnalystError("Could not reach the Anthropic API — check your connection.") from exc
