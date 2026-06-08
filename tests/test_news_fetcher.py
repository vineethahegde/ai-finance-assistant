"""Tests for the financial news fetcher tool."""
from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch

from src.tools.news_fetcher import _parse_news, format_news_summary


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _make_raw_entry(title: str, publisher: str = "Reuters", summary: str = "", url: str = "") -> dict:
    return {
        "content": {
            "title": title,
            "canonicalUrl": {"url": url},
            "provider": {"displayName": publisher},
            "pubDate": "2024-06-01T12:00:00Z",
            "summary": summary,
        }
    }


# ─────────────────────────────────────────────────────────────────────────────
# _parse_news
# ─────────────────────────────────────────────────────────────────────────────

class TestParseNews:
    def test_returns_list_of_dicts(self):
        raw = [_make_raw_entry("Markets surge on Fed news")]
        result = _parse_news(raw)
        assert isinstance(result, list)
        assert len(result) == 1
        assert isinstance(result[0], dict)

    def test_extracts_all_fields(self):
        raw = [_make_raw_entry("Big headline", publisher="Bloomberg", summary="Short summary", url="https://example.com")]
        result = _parse_news(raw)
        item = result[0]
        assert item["title"] == "Big headline"
        assert item["publisher"] == "Bloomberg"
        assert item["link"] == "https://example.com"
        assert "summary" in item
        assert "published_at" in item

    def test_skips_entries_without_title(self):
        raw = [
            {"content": {"title": "", "canonicalUrl": {"url": ""}, "provider": {}, "pubDate": ""}},
            _make_raw_entry("Valid headline"),
        ]
        result = _parse_news(raw)
        assert len(result) == 1
        assert result[0]["title"] == "Valid headline"

    def test_empty_input_returns_empty_list(self):
        assert _parse_news([]) == []

    def test_missing_content_key_handled(self):
        raw = [{"no_content": {}}]
        result = _parse_news(raw)
        assert result == []


# ─────────────────────────────────────────────────────────────────────────────
# format_news_summary
# ─────────────────────────────────────────────────────────────────────────────

class TestFormatNewsSummary:
    def test_returns_no_news_message_for_empty(self):
        result = format_news_summary([])
        assert "No recent news" in result

    def test_formats_title_and_publisher(self):
        items = [{"title": "Big rally", "publisher": "Reuters", "published_at": "2024-06-01", "summary": ""}]
        result = format_news_summary(items)
        assert "Big rally" in result
        assert "Reuters" in result

    def test_formats_multiple_items_numbered(self):
        items = [
            {"title": "News A", "publisher": "AP", "published_at": "2024-01-01", "summary": ""},
            {"title": "News B", "publisher": "BBC", "published_at": "2024-01-02", "summary": ""},
        ]
        result = format_news_summary(items)
        assert "1." in result
        assert "2." in result

    def test_summary_truncated_at_200_chars(self):
        long_summary = "x" * 300
        items = [{"title": "Story", "publisher": "P", "published_at": "2024-01-01", "summary": long_summary}]
        result = format_news_summary(items)
        assert len(result) < len(long_summary) + 200

    def test_date_trimmed_to_10_chars(self):
        items = [{"title": "Test", "publisher": "P", "published_at": "2024-06-01T12:00:00Z", "summary": ""}]
        result = format_news_summary(items)
        assert "2024-06-01" in result
        assert "T12:00:00Z" not in result


# ─────────────────────────────────────────────────────────────────────────────
# get_market_news  (integration-level, mocked)
# ─────────────────────────────────────────────────────────────────────────────

class TestGetMarketNews:
    def test_returns_list_for_ticker(self):
        with patch("src.tools.news_fetcher.yf.Ticker") as mock_cls:
            mock_ticker = MagicMock()
            mock_ticker.news = [
                _make_raw_entry("Apple earnings beat"),
                _make_raw_entry("New iPhone launch"),
            ]
            mock_cls.return_value = mock_ticker
            from src.tools.news_fetcher import get_market_news
            result = get_market_news("AAPL")
            assert isinstance(result, list)
            assert len(result) == 2

    def test_uses_spy_for_general_market(self):
        with patch("src.tools.news_fetcher.yf.Ticker") as mock_cls:
            mock_ticker = MagicMock()
            mock_ticker.news = []
            mock_cls.return_value = mock_ticker
            from src.tools.news_fetcher import get_market_news
            get_market_news("market")
            mock_cls.assert_called_with("SPY")

    def test_returns_empty_on_api_error(self):
        with patch("src.tools.news_fetcher.yf.Ticker") as mock_cls:
            mock_cls.side_effect = Exception("Network error")
            from src.tools.news_fetcher import get_market_news
            result = get_market_news("AAPL")
            assert result == []

    def test_respects_max_items(self):
        raw = [_make_raw_entry(f"News {i}") for i in range(20)]
        with patch("src.tools.news_fetcher.yf.Ticker") as mock_cls:
            mock_ticker = MagicMock()
            mock_ticker.news = raw
            mock_cls.return_value = mock_ticker
            from src.tools.news_fetcher import get_market_news
            result = get_market_news("AAPL", max_items=5)
            assert len(result) <= 5

    def test_none_news_returns_empty(self):
        with patch("src.tools.news_fetcher.yf.Ticker") as mock_cls:
            mock_ticker = MagicMock()
            mock_ticker.news = None
            mock_cls.return_value = mock_ticker
            from src.tools.news_fetcher import get_market_news
            result = get_market_news("SPY")
            assert result == []
