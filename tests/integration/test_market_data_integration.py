"""
Integration tests for the market data pipeline.

What runs FOR REAL (no mocks):
  - resolve_ticker() full routing logic (_looks_like_ticker heuristic)
  - get_stock_data() — data assembly, caching, error handling
  - format_stock_summary() — full formatting pipeline
  - In-memory cache (TTL check, hit/miss behaviour)

What is MOCKED:
  - yfinance.Ticker and yfinance.Search (avoid real network calls)
  - _fetch_ticker_info (the tenacity-wrapped yFinance call)

Run with:
    pytest tests/integration/test_market_data_integration.py -v
"""
from __future__ import annotations

import time
import pandas as pd
import pytest
from unittest.mock import MagicMock, patch, PropertyMock


# ── Sample data helpers ───────────────────────────────────────────────────────

def _mock_ticker_info() -> dict:
    return {
        "longName":          "Apple Inc.",
        "currentPrice":      175.50,
        "regularMarketPrice": 175.50,
        "sector":            "Technology",
        "industry":          "Consumer Electronics",
        "currency":          "USD",
        "marketCap":         2_800_000_000_000,
        "trailingPE":        28.5,
        "forwardPE":         25.0,
        "trailingEps":       6.16,
        "dividendYield":     0.005,
        "beta":              1.2,
        "volume":            50_000_000,
        "averageVolume":     60_000_000,
        "longBusinessSummary": "Apple designs, manufactures, and sells smartphones.",
    }


def _mock_history(rows: int = 30) -> pd.DataFrame:
    """Return a minimal OHLCV DataFrame."""
    dates = pd.date_range("2024-01-01", periods=rows, freq="D")
    return pd.DataFrame({
        "Open":   [170.0 + i * 0.1 for i in range(rows)],
        "High":   [172.0 + i * 0.1 for i in range(rows)],
        "Low":    [168.0 + i * 0.1 for i in range(rows)],
        "Close":  [171.0 + i * 0.1 for i in range(rows)],
        "Volume": [50_000_000] * rows,
    }, index=dates)


# ── resolve_ticker ────────────────────────────────────────────────────────────

class TestResolveTickerIntegration:
    """
    Test resolve_ticker() routing: ticker-like strings use fast_info,
    company names fall through to yf.Search.
    """

    def test_uppercase_ticker_uses_fast_info(self):
        with patch("src.tools.market_data.yf.Ticker") as mock_cls:
            mock_fi = MagicMock()
            mock_fi.last_price = 175.0
            mock_cls.return_value.fast_info = mock_fi
            from src.tools.market_data import resolve_ticker
            result = resolve_ticker("AAPL")
            assert result == "AAPL"
            # fast_info was accessed — Search should NOT have been called
            with patch("src.tools.market_data.yf.Search") as mock_search:
                resolve_ticker("MSFT")
                mock_search.assert_not_called()

    def test_company_name_routes_to_search(self):
        with patch("src.tools.market_data.yf.Search") as mock_search:
            mock_search.return_value.quotes = [{"symbol": "AAPL"}]
            from src.tools.market_data import resolve_ticker
            result = resolve_ticker("Apple")
            assert result == "AAPL"

    def test_mixed_case_company_name_resolved(self):
        with patch("src.tools.market_data.yf.Search") as mock_search:
            mock_search.return_value.quotes = [{"symbol": "TSLA"}]
            from src.tools.market_data import resolve_ticker
            result = resolve_ticker("Tesla")
            assert result == "TSLA"

    def test_invalid_ticker_with_no_search_results_returns_none(self):
        with patch("src.tools.market_data.yf.Ticker") as mock_cls, \
             patch("src.tools.market_data.yf.Search") as mock_search:
            mock_fi = MagicMock()
            mock_fi.last_price = None
            mock_cls.return_value.fast_info = mock_fi
            mock_search.return_value.quotes = []
            from src.tools.market_data import resolve_ticker
            result = resolve_ticker("ZZZZINVALID")
            assert result is None

    def test_short_all_caps_query_treated_as_ticker(self):
        """3-letter all-caps should try direct lookup, not search."""
        with patch("src.tools.market_data.yf.Ticker") as mock_cls, \
             patch("src.tools.market_data.yf.Search") as mock_search:
            mock_fi = MagicMock()
            mock_fi.last_price = 400.0
            mock_cls.return_value.fast_info = mock_fi
            from src.tools.market_data import resolve_ticker
            result = resolve_ticker("SPY")
            assert result == "SPY"
            mock_search.assert_not_called()


# ── get_stock_data ────────────────────────────────────────────────────────────

class TestGetStockDataIntegration:
    """Test the full get_stock_data() assembly pipeline with mocked yFinance."""

    @pytest.fixture(autouse=True)
    def clear_cache(self):
        """Clear the in-memory cache before each test to avoid cross-test interference."""
        import src.tools.market_data as md
        md._cache.clear()
        yield
        md._cache.clear()

    def _patch_yfinance(self, ticker_info=None, history_1m=None, history_1y=None, news=None):
        """Context manager that patches all yFinance calls used by get_stock_data."""
        info = ticker_info or _mock_ticker_info()
        hist_1m = history_1m if history_1m is not None else _mock_history(30)
        hist_1y = history_1y if history_1y is not None else _mock_history(252)
        raw_news = news or []

        ticker_mock = MagicMock()
        ticker_mock.info = info
        ticker_mock.news = raw_news
        ticker_mock.history.side_effect = lambda period: hist_1m if period == "1mo" else hist_1y

        return patch("src.tools.market_data.yf.Ticker", return_value=ticker_mock)

    def test_returns_complete_data_structure(self):
        with patch("src.tools.market_data.resolve_ticker", return_value="AAPL"), \
             patch("src.tools.market_data._fetch_ticker_info", return_value=_mock_ticker_info()), \
             self._patch_yfinance():
            from src.tools.market_data import get_stock_data
            result = get_stock_data("AAPL")

        assert result.get("error") is None
        expected_keys = [
            "ticker", "company_name", "sector", "current_price",
            "market_cap", "pe_ratio", "beta", "dividend_yield",
            "week_52_high", "week_52_low", "price_change_1d",
            "price_change_pct_1d", "history_1m", "history_1y",
        ]
        for key in expected_keys:
            assert key in result, f"Missing key: {key}"

    def test_current_price_populated(self):
        with patch("src.tools.market_data.resolve_ticker", return_value="AAPL"), \
             patch("src.tools.market_data._fetch_ticker_info", return_value=_mock_ticker_info()), \
             self._patch_yfinance():
            from src.tools.market_data import get_stock_data
            result = get_stock_data("AAPL")
        assert result["current_price"] == 175.50

    def test_52_week_high_low_computed_from_history(self):
        with patch("src.tools.market_data.resolve_ticker", return_value="AAPL"), \
             patch("src.tools.market_data._fetch_ticker_info", return_value=_mock_ticker_info()), \
             self._patch_yfinance():
            from src.tools.market_data import get_stock_data
            result = get_stock_data("AAPL")
        assert result["week_52_high"] is not None
        assert result["week_52_low"] is not None
        assert result["week_52_high"] >= result["week_52_low"]

    def test_price_change_calculated(self):
        with patch("src.tools.market_data.resolve_ticker", return_value="AAPL"), \
             patch("src.tools.market_data._fetch_ticker_info", return_value=_mock_ticker_info()), \
             self._patch_yfinance():
            from src.tools.market_data import get_stock_data
            result = get_stock_data("AAPL")
        assert result["price_change_1d"] is not None
        assert result["price_change_pct_1d"] is not None

    def test_history_returned_as_list_of_dicts(self):
        with patch("src.tools.market_data.resolve_ticker", return_value="AAPL"), \
             patch("src.tools.market_data._fetch_ticker_info", return_value=_mock_ticker_info()), \
             self._patch_yfinance():
            from src.tools.market_data import get_stock_data
            result = get_stock_data("AAPL")
        assert isinstance(result["history_1m"], list)
        assert len(result["history_1m"]) > 0

    def test_error_when_ticker_unresolvable(self):
        with patch("src.tools.market_data.resolve_ticker", return_value=None):
            from src.tools.market_data import get_stock_data
            result = get_stock_data("XYZINVALID")
        assert result["error"] is not None
        assert "Could not resolve" in result["error"]

    def test_second_call_hits_cache(self):
        with patch("src.tools.market_data.resolve_ticker", return_value="AAPL") as mock_resolve, \
             patch("src.tools.market_data._fetch_ticker_info", return_value=_mock_ticker_info()) as mock_fetch, \
             self._patch_yfinance():
            from src.tools.market_data import get_stock_data
            get_stock_data("AAPL")   # first call — populates cache
            get_stock_data("AAPL")   # second call — should hit cache

        # resolve_ticker called twice but _fetch_ticker_info only once (cache hit)
        assert mock_resolve.call_count == 2
        assert mock_fetch.call_count == 1

    def test_cache_expires_after_ttl(self):
        import src.tools.market_data as md
        with patch("src.tools.market_data.resolve_ticker", return_value="TSLA"), \
             patch("src.tools.market_data._fetch_ticker_info", return_value=_mock_ticker_info()) as mock_fetch, \
             self._patch_yfinance():
            from src.tools.market_data import get_stock_data
            get_stock_data("TSLA")
            # Manually expire the cache entry
            md._cache["TSLA"] = (time.time() - 99999, md._cache["TSLA"][1])
            get_stock_data("TSLA")  # cache expired — should re-fetch

        assert mock_fetch.call_count == 2  # fetched twice


# ── format_stock_summary ──────────────────────────────────────────────────────

class TestFormatStockSummaryIntegration:
    """
    Test the full format_stock_summary() pipeline from raw data dict to
    markdown string — verifies all sections are rendered correctly.
    """

    @pytest.fixture
    def full_data(self):
        return {
            "ticker": "AAPL",
            "company_name": "Apple Inc.",
            "sector": "Technology",
            "industry": "Consumer Electronics",
            "current_price": 175.50,
            "currency": "USD",
            "market_cap": 2_800_000_000_000,
            "pe_ratio": 28.5,
            "forward_pe": 25.0,
            "eps": 6.16,
            "dividend_yield": 0.005,
            "beta": 1.2,
            "price_change_1d": 2.50,
            "price_change_pct_1d": 1.45,
            "week_52_high": 199.0,
            "week_52_low": 124.17,
            "volume": 50_000_000,
            "news": [
                {"title": "Apple beats Q1 estimates", "publisher": "Reuters", "link": ""},
                {"title": "New product announced",    "publisher": "Bloomberg", "link": ""},
            ],
            "error": None,
        }

    def test_company_name_and_ticker_in_output(self, full_data):
        from src.tools.market_data import format_stock_summary
        result = format_stock_summary(full_data)
        assert "Apple Inc." in result
        assert "AAPL" in result

    def test_sector_and_industry_shown(self, full_data):
        from src.tools.market_data import format_stock_summary
        result = format_stock_summary(full_data)
        assert "Technology" in result
        assert "Consumer Electronics" in result

    def test_price_formatted_correctly(self, full_data):
        from src.tools.market_data import format_stock_summary
        result = format_stock_summary(full_data)
        assert "$175.50" in result

    def test_positive_change_shows_up_arrow(self, full_data):
        from src.tools.market_data import format_stock_summary
        result = format_stock_summary(full_data)
        assert "▲" in result

    def test_negative_change_shows_down_arrow(self, full_data):
        from src.tools.market_data import format_stock_summary
        full_data["price_change_1d"] = -3.0
        full_data["price_change_pct_1d"] = -1.69
        result = format_stock_summary(full_data)
        assert "▼" in result

    def test_market_cap_in_billions(self, full_data):
        from src.tools.market_data import format_stock_summary
        result = format_stock_summary(full_data)
        assert "2800.00B" in result or "2800" in result

    def test_pe_ratio_shown(self, full_data):
        from src.tools.market_data import format_stock_summary
        result = format_stock_summary(full_data)
        assert "28.50" in result

    def test_52_week_range_shown(self, full_data):
        from src.tools.market_data import format_stock_summary
        result = format_stock_summary(full_data)
        assert "52-Week" in result
        assert "199" in result
        assert "124" in result

    def test_news_headlines_included(self, full_data):
        from src.tools.market_data import format_stock_summary
        result = format_stock_summary(full_data)
        assert "Apple beats Q1 estimates" in result

    def test_error_data_returns_error_string(self):
        from src.tools.market_data import format_stock_summary
        result = format_stock_summary({"error": "Ticker not found", "ticker": "ZZZZ"})
        assert "Error" in result
        assert "Ticker not found" in result

    def test_missing_optional_fields_no_crash(self):
        """A minimal data dict (only ticker + company_name) should not raise."""
        from src.tools.market_data import format_stock_summary
        result = format_stock_summary({
            "ticker": "XYZ",
            "company_name": "XYZ Corp",
            "sector": "N/A",
            "industry": "N/A",
            "current_price": None,
            "error": None,
        })
        assert "XYZ Corp" in result
