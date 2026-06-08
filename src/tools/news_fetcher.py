"""Financial news fetcher — uses yFinance news as primary source."""
from __future__ import annotations

from typing import Any

import yfinance as yf

from src.utils.helpers import get_logger

logger = get_logger(__name__)


def get_market_news(topic: str = "market", max_items: int = 10) -> list[dict[str, Any]]:
    """
    Fetch recent financial news.
    - If topic looks like a ticker/company, fetches news for that ticker.
    - Otherwise fetches general market news via SPY (S&P 500 ETF as proxy).
    """
    try:
        # Use SPY as a proxy for general market news
        ticker_symbol = topic if len(topic) <= 5 and topic.isalpha() else "SPY"
        ticker = yf.Ticker(ticker_symbol.upper())
        raw_news = ticker.news or []
        return _parse_news(raw_news[:max_items])
    except Exception as exc:
        logger.warning("News fetch failed for '%s': %s", topic, exc)
        return []


def _parse_news(raw: list[dict]) -> list[dict[str, Any]]:
    items = []
    for entry in raw:
        content = entry.get("content", {})
        title = content.get("title", "")
        link = content.get("canonicalUrl", {}).get("url", "")
        publisher = content.get("provider", {}).get("displayName", "")
        pub_date = content.get("pubDate", "")
        summary = content.get("summary", "")

        if title:
            items.append(
                {
                    "title": title,
                    "link": link,
                    "publisher": publisher,
                    "published_at": pub_date,
                    "summary": summary,
                }
            )
    return items


def format_news_summary(news_items: list[dict]) -> str:
    """Format a list of news dicts into a readable string."""
    if not news_items:
        return "No recent news found."

    lines = []
    for i, item in enumerate(news_items, 1):
        title = item.get("title", "")
        publisher = item.get("publisher", "")
        pub_date = item.get("published_at", "")
        summary = item.get("summary", "")

        entry = f"{i}. **{title}**"
        if publisher:
            entry += f" — *{publisher}*"
        if pub_date:
            entry += f" ({pub_date[:10]})"
        if summary:
            entry += f"\n   {summary[:200]}..."
        lines.append(entry)

    return "\n\n".join(lines)
