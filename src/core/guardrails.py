"""Input guardrails — validate, sanitize, and resolve ticker/company names."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

import yfinance as yf

from src.core.config import get_settings
from src.utils.helpers import get_logger, is_likely_ticker

logger = get_logger(__name__)
settings = get_settings()

# Terms that indicate financial harm / off-topic abuse
_BLOCKED_PATTERNS = [
    r"\bpump.and.dump\b",
    r"\binsider.trading\b",
    r"\bmarket.manipulation\b",
    r"\bfraud\b",
    r"\blaunder\b",
    r"\bscam\b",
    r"\billegal\b",
]
_BLOCKED_RE = re.compile("|".join(_BLOCKED_PATTERNS), re.IGNORECASE)


@dataclass
class GuardrailResult:
    is_valid: bool
    sanitized_input: str
    error_message: str = ""
    resolved_tickers: list[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.resolved_tickers is None:
            self.resolved_tickers = []


def resolve_ticker(query: str) -> Optional[str]:
    """
    Resolve a ticker symbol or company name to a canonical ticker.
    1. If it already looks like a ticker, verify it with yFinance.
    2. Otherwise, use yf.Search to find the best match by company name.
    Returns None if resolution fails.
    """
    token = query.strip().upper()

    if is_likely_ticker(token):
        try:
            info = yf.Ticker(token).fast_info
            # fast_info raises if ticker is invalid
            _ = info.market_cap
            logger.debug("Ticker '%s' verified directly.", token)
            return token
        except Exception:
            logger.debug("'%s' looks like a ticker but yFinance rejected it.", token)

    # Company name search
    try:
        results = yf.Search(query, max_results=5).quotes
        if results:
            best = results[0]
            ticker = best.get("symbol", "")
            logger.debug("Resolved '%s' → '%s' via company name search.", query, ticker)
            return ticker if ticker else None
    except Exception as exc:
        logger.warning("yFinance search failed for '%s': %s", query, exc)

    return None


def _extract_ticker_candidates(text: str) -> list[str]:
    """Find all words that look like tickers in the user input."""
    words = re.findall(r"\b[A-Z]{1,5}(?:\.[A-Z]{1,2})?\b", text.upper())
    return list(dict.fromkeys(words))  # deduplicate, preserve order


def validate_input(user_input: str) -> GuardrailResult:
    """
    Run all guardrail checks on raw user input.
    Returns a GuardrailResult with is_valid, sanitized text, and resolved tickers.
    """
    # 1. Length checks
    stripped = user_input.strip()
    if len(stripped) < settings.min_input_length:
        return GuardrailResult(
            is_valid=False,
            sanitized_input=stripped,
            error_message="Your message is too short. Please provide more detail.",
        )

    if len(stripped) > settings.max_input_length:
        return GuardrailResult(
            is_valid=False,
            sanitized_input=stripped,
            error_message=(
                f"Your message exceeds the {settings.max_input_length}-character limit. "
                "Please shorten your query."
            ),
        )

    # 2. Content filter
    if _BLOCKED_RE.search(stripped):
        return GuardrailResult(
            is_valid=False,
            sanitized_input=stripped,
            error_message=(
                "Your query contains terms that fall outside the scope of this financial "
                "education assistant. Please ask about legal investment topics."
            ),
        )

    # 3. Ticker / company resolution (best-effort, non-blocking)
    resolved: list[str] = []
    candidates = _extract_ticker_candidates(stripped)
    for candidate in candidates[:5]:  # limit to 5 candidates to avoid slow startup
        resolved_ticker = resolve_ticker(candidate)
        if resolved_ticker and resolved_ticker not in resolved:
            resolved.append(resolved_ticker)

    # 4. Sanitize — collapse excessive whitespace
    sanitized = re.sub(r"\s+", " ", stripped)

    return GuardrailResult(
        is_valid=True,
        sanitized_input=sanitized,
        resolved_tickers=resolved,
    )
