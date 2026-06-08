"""Tests for RAG pipeline (retriever and ingest)."""
from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch

from src.rag.retriever import format_context
from src.rag.ingest import CATEGORY_MAP, _get_category


class TestFormatContext:
    def test_empty_results_returns_empty_string(self):
        result = format_context([])
        assert result == ""

    def test_single_result_formatted(self):
        results = [
            {"text": "Stocks are ownership shares.", "source": "02_stocks_basics.md", "score": 0.95}
        ]
        formatted = format_context(results)
        assert "Stocks are ownership shares." in formatted
        assert "Stocks Basics" in formatted  # source name formatted

    def test_multiple_results_separated(self):
        results = [
            {"text": "First chunk.", "source": "01_intro.md", "score": 0.95},
            {"text": "Second chunk.", "source": "02_stocks.md", "score": 0.87},
        ]
        formatted = format_context(results, include_sources=True)
        assert "First chunk." in formatted
        assert "Second chunk." in formatted
        assert "---" in formatted  # separator

    def test_without_sources(self):
        results = [
            {"text": "Test content.", "source": "test.md", "score": 0.90}
        ]
        formatted = format_context(results, include_sources=False)
        assert "Test content." in formatted
        assert "Source" not in formatted

    def test_score_displayed(self):
        results = [
            {"text": "Content.", "source": "file.md", "score": 0.92}
        ]
        formatted = format_context(results)
        assert "0.92" in formatted


class TestRetrieve:
    def test_retrieve_returns_list(self):
        with patch("src.rag.retriever._get_collection") as mock_col_factory, \
             patch("src.rag.retriever._get_embedder") as mock_emb_factory:

            mock_embedder = MagicMock()
            mock_embedder.embed_query.return_value = [0.1] * 384
            mock_emb_factory.return_value = mock_embedder

            mock_collection = MagicMock()
            mock_collection.count.return_value = 10
            mock_collection.query.return_value = {
                "documents": [["Stocks are ownership shares."]],
                "metadatas": [[{"source": "02_stocks.md"}]],
                "distances": [[0.05]],
            }
            mock_col_factory.return_value = mock_collection

            from src.rag.retriever import retrieve
            results = retrieve("What is a stock?")
            assert isinstance(results, list)
            assert len(results) > 0
            assert "text" in results[0]
            assert "source" in results[0]
            assert "score" in results[0]

    def test_empty_query_returns_empty(self):
        from src.rag.retriever import retrieve
        results = retrieve("")
        assert results == []

    def test_empty_collection_returns_empty(self):
        with patch("src.rag.retriever._get_collection") as mock_col_factory, \
             patch("src.rag.retriever._get_embedder") as mock_emb_factory:

            mock_embedder = MagicMock()
            mock_embedder.embed_query.return_value = [0.1] * 384
            mock_emb_factory.return_value = mock_embedder

            mock_collection = MagicMock()
            mock_collection.count.return_value = 0
            mock_col_factory.return_value = mock_collection

            from src.rag.retriever import retrieve
            results = retrieve("What is investing?")
            assert results == []

    def test_retrieval_error_returns_empty(self):
        with patch("src.rag.retriever._get_collection") as mock_col_factory, \
             patch("src.rag.retriever._get_embedder") as mock_emb_factory:

            mock_embedder = MagicMock()
            mock_embedder.embed_query.side_effect = Exception("Embedding failed")
            mock_emb_factory.return_value = mock_embedder
            mock_col_factory.return_value = MagicMock()

            from src.rag.retriever import retrieve
            results = retrieve("What is a bond?")
            assert results == []


class TestRetrieveAndFormat:
    def test_returns_string(self):
        with patch("src.rag.retriever.retrieve") as mock_retrieve:
            mock_retrieve.return_value = [
                {"text": "Stocks are ownership shares.", "source": "02_stocks.md", "score": 0.95, "category": "education"}
            ]
            from src.rag.retriever import retrieve_and_format
            result = retrieve_and_format("What is a stock?")
            assert isinstance(result, str)
            assert len(result) > 0

    def test_empty_retrieval_returns_empty_string(self):
        with patch("src.rag.retriever.retrieve") as mock_retrieve:
            mock_retrieve.return_value = []
            from src.rag.retriever import retrieve_and_format
            result = retrieve_and_format("test query")
            assert result == ""

    def test_category_passed_through(self):
        with patch("src.rag.retriever.retrieve") as mock_retrieve:
            mock_retrieve.return_value = []
            from src.rag.retriever import retrieve_and_format
            retrieve_and_format("capital gains", category="tax")
            _, kwargs = mock_retrieve.call_args
            assert kwargs.get("category") == "tax"


class TestRetrieveWithSources:
    def test_returns_tuple_of_str_and_list(self):
        with patch("src.rag.retriever.retrieve") as mock_retrieve:
            mock_retrieve.return_value = [
                {"text": "Tax info.", "source": "09_capital_gains_taxes.md", "score": 0.88, "category": "tax"},
            ]
            from src.rag.retriever import retrieve_with_sources
            context, sources = retrieve_with_sources("capital gains")
            assert isinstance(context, str)
            assert isinstance(sources, list)

    def test_source_names_are_human_readable(self):
        with patch("src.rag.retriever.retrieve") as mock_retrieve:
            mock_retrieve.return_value = [
                {"text": "Content.", "source": "09_capital_gains_taxes.md", "score": 0.9, "category": "tax"},
            ]
            from src.rag.retriever import retrieve_with_sources
            _, sources = retrieve_with_sources("capital gains")
            assert "09 Capital Gains Taxes" in sources or "Capital Gains Taxes" in sources[0]

    def test_duplicate_sources_deduplicated(self):
        with patch("src.rag.retriever.retrieve") as mock_retrieve:
            mock_retrieve.return_value = [
                {"text": "Chunk 1.", "source": "09_capital_gains_taxes.md", "score": 0.95, "category": "tax"},
                {"text": "Chunk 2.", "source": "09_capital_gains_taxes.md", "score": 0.91, "category": "tax"},
            ]
            from src.rag.retriever import retrieve_with_sources
            _, sources = retrieve_with_sources("capital gains")
            # Should deduplicate to a single entry
            assert len(sources) == 1

    def test_empty_results_returns_empty_sources(self):
        with patch("src.rag.retriever.retrieve") as mock_retrieve:
            mock_retrieve.return_value = []
            from src.rag.retriever import retrieve_with_sources
            context, sources = retrieve_with_sources("query with no results")
            assert context == ""
            assert sources == []


class TestCategoryFilter:
    def test_retrieve_passes_category_to_chroma(self):
        with patch("src.rag.retriever._get_collection") as mock_col_factory, \
             patch("src.rag.retriever._get_embedder") as mock_emb_factory:

            mock_embedder = MagicMock()
            mock_embedder.embed_query.return_value = [0.1] * 384
            mock_emb_factory.return_value = mock_embedder

            mock_collection = MagicMock()
            mock_collection.count.return_value = 50
            mock_collection.query.return_value = {
                "documents": [[]],
                "metadatas": [[]],
                "distances": [[]],
            }
            mock_col_factory.return_value = mock_collection

            from src.rag.retriever import retrieve
            retrieve("capital gains", category="tax")

            call_kwargs = mock_collection.query.call_args[1]
            assert call_kwargs.get("where") == {"category": "tax"}

    def test_retrieve_no_filter_when_category_none(self):
        with patch("src.rag.retriever._get_collection") as mock_col_factory, \
             patch("src.rag.retriever._get_embedder") as mock_emb_factory:

            mock_embedder = MagicMock()
            mock_embedder.embed_query.return_value = [0.1] * 384
            mock_emb_factory.return_value = mock_embedder

            mock_collection = MagicMock()
            mock_collection.count.return_value = 50
            mock_collection.query.return_value = {
                "documents": [[]],
                "metadatas": [[]],
                "distances": [[]],
            }
            mock_col_factory.return_value = mock_collection

            from src.rag.retriever import retrieve
            retrieve("what is investing", category=None)

            call_kwargs = mock_collection.query.call_args[1]
            assert "where" not in call_kwargs


class TestCategoryMap:
    def test_all_50_files_have_a_category(self):
        """Every knowledge-base file should map to a known category."""
        known_categories = {"education", "portfolio", "market", "tax", "planning"}
        for i in range(1, 51):
            prefix = f"{i:02d}_"
            category = _get_category(prefix + "something.md")
            assert category in known_categories, f"File {prefix} has unknown category '{category}'"

    def test_tax_files_categorised_correctly(self):
        assert _get_category("09_capital_gains_taxes.md") == "tax"
        assert _get_category("23_tax_loss_harvesting.md") == "tax"
        assert _get_category("46_tax_advantaged_strategies.md") == "tax"

    def test_market_files_categorised_correctly(self):
        assert _get_category("14_market_cycles.md") == "market"
        assert _get_category("25_sp500_and_market_indices.md") == "market"

    def test_planning_files_categorised_correctly(self):
        assert _get_category("21_retirement_planning.md") == "planning"
        assert _get_category("50_financial_planning_lifecycle.md") == "planning"

    def test_unknown_prefix_defaults_to_education(self):
        assert _get_category("99_unknown_topic.md") == "education"
