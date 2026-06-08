"""yFinance market data tool — accepts ticker symbols OR company names."""
from __future__ import annotations

import time
from functools import lru_cache
from typing import Any, Optional

import yfinance as yf
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.core.config import get_settings
from src.utils.helpers import format_currency, format_percent, get_logger, safe_get

logger = get_logger(__name__)
settings = get_settings()

# Simple in-memory cache: ticker → (timestamp, data)
_cache: dict[str, tuple[float, dict]] = {}


def _looks_like_ticker(s: str) -> bool:
    """True when the string pattern matches a stock ticker (e.g. AAPL, BRK-B, BTC-USD)."""
    import re
    return bool(re.match(r'^[A-Z]{1,5}([.\-][A-Z]{1,3})?$', s.upper())) and s == s.upper()


def resolve_ticker(query: str) -> Optional[str]:
    """Resolve a ticker symbol or company name to a canonical ticker symbol."""
    query = query.strip()
    if not query:
        return None

    # Only attempt a direct ticker lookup when the input already looks like a
    # ticker symbol (short, all-uppercase, no spaces).  Company names like
    # "Apple" or "Tesla" are routed straight to the name-search so we never
    # accidentally return "APPLE" or "TESLA" as valid symbols.
    if _looks_like_ticker(query):
        try:
            fi = yf.Ticker(query).fast_info
            last_price = getattr(fi, "last_price", None)
            # Guard against NaN which is truthy but not a real price
            if last_price is not None and not (last_price != last_price) and last_price > 0:
                return query.upper()
        except Exception:
            pass

    # Company-name search — also handles tickers that failed the direct check
    try:
        results = yf.Search(query, max_results=5).quotes
        if results:
            symbol = results[0].get("symbol", "")
            if symbol:
                logger.info("Resolved '%s' → '%s'", query, symbol)
                return symbol
    except Exception as exc:
        logger.warning("yFinance search failed for '%s': %s", query, exc)

    return None


def _get_cached(ticker: str) -> Optional[dict]:
    if ticker in _cache:
        ts, data = _cache[ticker]
        if time.time() - ts < settings.market_cache_ttl:
            return data
    return None


@retry(
    retry=retry_if_exception_type(Exception),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    stop=stop_after_attempt(3),
    reraise=False,
)
def _fetch_ticker_info(ticker_symbol: str) -> dict:
    """Fetch yFinance ticker info with retries."""
    ticker = yf.Ticker(ticker_symbol)
    return ticker.info


def get_stock_data(query: str) -> dict[str, Any]:
    """
    Fetch comprehensive stock data for a given ticker or company name.
    Returns a structured dict with price, fundamentals, history, and news.
    """
    ticker_symbol = resolve_ticker(query)
    if not ticker_symbol:
        return {"error": f"Could not resolve '{query}' to a valid ticker symbol."}

    cached = _get_cached(ticker_symbol)
    if cached:
        logger.debug("Cache hit for %s", ticker_symbol)
        return cached

    try:
        ticker = yf.Ticker(ticker_symbol)
        info = _fetch_ticker_info(ticker_symbol) or ticker.info

        # Current price
        current_price = (
            info.get("currentPrice")
            or info.get("regularMarketPrice")
            or info.get("previousClose")
        )

        # Historical data (1 month, daily)
        hist_1m = ticker.history(period="1mo")
        hist_1y = ticker.history(period="1y")

        price_change_1d = None
        price_change_pct_1d = None
        if not hist_1m.empty and len(hist_1m) >= 2:
            prev_close = hist_1m["Close"].iloc[-2]
            last_close = hist_1m["Close"].iloc[-1]
            price_change_1d = last_close - prev_close
            price_change_pct_1d = (price_change_1d / prev_close) * 100

        # 52-week high/low from 1y history
        week_52_high = float(hist_1y["High"].max()) if not hist_1y.empty else None
        week_52_low = float(hist_1y["Low"].min()) if not hist_1y.empty else None

        # Recent news
        try:
            news_items = ticker.news[:5] if ticker.news else []
        except Exception:
            news_items = []

        result = {
            "ticker": ticker_symbol,
            "company_name": info.get("longName", ticker_symbol),
            "sector": info.get("sector", "N/A"),
            "industry": info.get("industry", "N/A"),
            "current_price": current_price,
            "currency": info.get("currency", "USD"),
            "market_cap": info.get("marketCap"),
            "pe_ratio": info.get("trailingPE"),
            "forward_pe": info.get("forwardPE"),
            "eps": info.get("trailingEps"),
            "dividend_yield": info.get("dividendYield"),
            "beta": info.get("beta"),
            "price_change_1d": price_change_1d,
            "price_change_pct_1d": price_change_pct_1d,
            "week_52_high": week_52_high,
            "week_52_low": week_52_low,
            "volume": info.get("volume"),
            "avg_volume": info.get("averageVolume"),
            "description": info.get("longBusinessSummary", ""),
            "history_1m": hist_1m.reset_index().to_dict(orient="records") if not hist_1m.empty else [],
            "history_1y": hist_1y.reset_index().to_dict(orient="records") if not hist_1y.empty else [],
            "news": [
                {
                    "title": n.get("content", {}).get("title", ""),
                    "link": n.get("content", {}).get("canonicalUrl", {}).get("url", ""),
                    "publisher": n.get("content", {}).get("provider", {}).get("displayName", ""),
                }
                for n in news_items
            ],
            "error": None,
        }

        _cache[ticker_symbol] = (time.time(), result)
        return result

    except Exception as exc:
        logger.error("Failed to fetch data for %s: %s", ticker_symbol, exc)
        return {"ticker": ticker_symbol, "error": str(exc)}


def format_stock_summary(data: dict) -> str:
    """Format stock data dict into a readable text summary."""
    if data.get("error"):
        return f"Error fetching data: {data['error']}"

    ticker = data.get("ticker", "N/A")
    name = data.get("company_name", ticker)
    price = data.get("current_price")
    change = data.get("price_change_1d")
    change_pct = data.get("price_change_pct_1d")
    market_cap = data.get("market_cap")
    pe = data.get("pe_ratio")
    beta = data.get("beta")
    div_yield = data.get("dividend_yield")
    high_52 = data.get("week_52_high")
    low_52 = data.get("week_52_low")

    lines = [
        f"**{name} ({ticker})**",
        f"Sector: {data.get('sector', 'N/A')} | Industry: {data.get('industry', 'N/A')}",
        "",
        f"**Current Price:** {format_currency(price) if price else 'N/A'}",
    ]

    if change is not None and change_pct is not None:
        direction = "▲" if change >= 0 else "▼"
        lines.append(
            f"**1-Day Change:** {direction} {format_currency(abs(change))} ({format_percent(abs(change_pct))})"
        )

    if market_cap:
        mc_b = market_cap / 1e9
        lines.append(f"**Market Cap:** ${mc_b:.2f}B")

    if pe:
        lines.append(f"**P/E Ratio:** {pe:.2f}")

    if beta:
        lines.append(f"**Beta:** {beta:.2f}")

    if div_yield:
        lines.append(f"**Dividend Yield:** {format_percent(div_yield * 100)}")

    if high_52 and low_52:
        lines.append(f"**52-Week Range:** {format_currency(low_52)} – {format_currency(high_52)}")

    if data.get("news"):
        lines.append("\n**Recent News:**")
        for item in data["news"][:3]:
            title = item.get("title", "")
            publisher = item.get("publisher", "")
            if title:
                lines.append(f"- {title}" + (f" ({publisher})" if publisher else ""))

    return "\n".join(lines)
