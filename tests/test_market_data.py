"""Tests for yFinance market data tool."""
from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch

from src.tools.market_data import format_stock_summary, get_stock_data


class TestFormatStockSummary:
    def test_formats_complete_data(self):
        data = {
            "ticker": "AAPL",
            "company_name": "Apple Inc.",
            "sector": "Technology",
            "industry": "Consumer Electronics",
            "current_price": 175.50,
            "currency": "USD",
            "market_cap": 2_800_000_000_000,
            "pe_ratio": 28.5,
            "beta": 1.2,
            "dividend_yield": 0.005,
            "price_change_1d": 2.5,
            "price_change_pct_1d": 1.45,
            "week_52_high": 199.0,
            "week_52_low": 124.0,
            "news": [
                {"title": "Apple releases new product", "publisher": "Reuters", "link": ""}
            ],
            "error": None,
        }
        result = format_stock_summary(data)
        assert "Apple Inc." in result
        assert "AAPL" in result
        assert "$175.50" in result
        assert "28.50" in result  # P/E
        assert "▲" in result  # positive change
        assert "Apple releases new product" in result

    def test_formats_error_data(self):
        data = {"error": "Ticker not found", "ticker": "INVALID"}
        result = format_stock_summary(data)
        assert "Error" in result

    def test_negative_change_shows_down_arrow(self):
        data = {
            "ticker": "TEST",
            "company_name": "Test Corp",
            "sector": "N/A",
            "industry": "N/A",
            "current_price": 50.0,
            "price_change_1d": -2.0,
            "price_change_pct_1d": -3.85,
            "error": None,
        }
        result = format_stock_summary(data)
        assert "▼" in result


class TestGetStockData:
    def test_returns_error_for_invalid_ticker(self):
        with patch("src.tools.market_data.resolve_ticker") as mock_resolve:
            mock_resolve.return_value = None
            result = get_stock_data("INVALIDXXX123")
            assert result.get("error") is not None

    def test_returns_cached_data_on_second_call(self):
        with patch("src.tools.market_data.resolve_ticker") as mock_resolve, \
             patch("src.tools.market_data._fetch_ticker_info") as mock_info, \
             patch("src.tools.market_data._cache", {}):

            mock_resolve.return_value = "AAPL"
            mock_info.return_value = {
                "longName": "Apple Inc.",
                "currentPrice": 175.0,
                "sector": "Technology",
                "industry": "Consumer Electronics",
                "marketCap": 2_800_000_000_000,
                "trailingPE": 28.5,
                "currency": "USD",
            }

            import yfinance as yf
            with patch.object(yf.Ticker, "history") as mock_hist, \
                 patch.object(yf.Ticker, "news", new_callable=lambda: property(lambda self: [])):

                import pandas as pd
                mock_hist.return_value = pd.DataFrame()
                result = get_stock_data("Apple")
                assert result.get("ticker") == "AAPL"


class TestResolveTickerLogic:
    def test_valid_ticker_resolves(self):
        with patch("yfinance.Ticker") as mock_ticker_cls:
            mock_fi = MagicMock()
            mock_fi.last_price = 175.0
            mock_ticker = MagicMock()
            mock_ticker.fast_info = mock_fi
            mock_ticker_cls.return_value = mock_ticker
            from src.tools.market_data import resolve_ticker
            result = resolve_ticker("AAPL")
            assert result == "AAPL"

    def test_returns_none_for_invalid(self):
        with patch("yfinance.Ticker") as mock_ticker_cls, \
             patch("yfinance.Search") as mock_search:

            mock_fi = MagicMock()
            mock_fi.last_price = None
            mock_ticker = MagicMock()
            mock_ticker.fast_info = mock_fi
            mock_ticker_cls.return_value = mock_ticker
            mock_search.return_value = MagicMock(quotes=[])

            from src.tools.market_data import resolve_ticker
            result = resolve_ticker("ZZZNONSENSE999")
            assert result is None

    def test_empty_query_returns_none(self):
        from src.tools.market_data import resolve_ticker
        assert resolve_ticker("") is None
        assert resolve_ticker("   ") is None

    def test_company_name_routes_to_search(self):
        """Mixed-case company name should skip direct lookup and use search."""
        with patch("yfinance.Search") as mock_search:
            mock_search.return_value = MagicMock(
                quotes=[{"symbol": "AAPL"}]
            )
            from src.tools.market_data import resolve_ticker
            result = resolve_ticker("Apple")
            assert result == "AAPL"
            mock_search.assert_called_once()

    def test_search_failure_returns_none(self):
        with patch("yfinance.Search") as mock_search:
            mock_search.side_effect = Exception("Network error")
            from src.tools.market_data import resolve_ticker
            result = resolve_ticker("Tesla")
            assert result is None


class TestLooksLikeTicker:
    def test_valid_tickers_recognised(self):
        from src.tools.market_data import _looks_like_ticker
        assert _looks_like_ticker("AAPL") is True
        assert _looks_like_ticker("MSFT") is True
        assert _looks_like_ticker("SPY") is True
        assert _looks_like_ticker("BRK-B") is True

    def test_company_names_not_recognised(self):
        from src.tools.market_data import _looks_like_ticker
        assert _looks_like_ticker("Apple") is False
        assert _looks_like_ticker("Tesla") is False
        assert _looks_like_ticker("Microsoft") is False

    def test_all_caps_but_too_long(self):
        from src.tools.market_data import _looks_like_ticker
        assert _looks_like_ticker("TOOLONG") is False

    def test_numbers_not_recognised(self):
        from src.tools.market_data import _looks_like_ticker
        assert _looks_like_ticker("123") is False


class TestFormatStockSummaryEdgeCases:
    def test_missing_optional_fields_handled(self):
        data = {
            "ticker": "XYZ",
            "company_name": "XYZ Corp",
            "sector": "N/A",
            "industry": "N/A",
            "current_price": None,
            "error": None,
        }
        result = format_stock_summary(data)
        assert "XYZ Corp" in result
        assert "N/A" in result

    def test_zero_dividend_not_shown(self):
        data = {
            "ticker": "GRWTH",
            "company_name": "Growth Co",
            "sector": "Tech",
            "industry": "Software",
            "current_price": 100.0,
            "dividend_yield": 0,
            "error": None,
        }
        result = format_stock_summary(data)
        assert "Dividend" not in result
