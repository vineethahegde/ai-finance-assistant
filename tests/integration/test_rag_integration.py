"""
Integration tests for the RAG pipeline.

What runs FOR REAL (no mocks):
  - ChromaDB collection creation, document insertion, and querying
  - Category metadata stored and filtered with ChromaDB where-clauses
  - format_context() and retrieve_with_sources() formatting logic
  - _get_category() and CATEGORY_MAP mapping logic

What is MOCKED:
  - HuggingFace embedding model (returns fixed-length random vectors so the
    model doesn't need to be downloaded in CI / test environments)

Run with:
    pytest tests/integration/test_rag_integration.py -v
"""
from __future__ import annotations

import random
import tempfile
import pytest
from unittest.mock import MagicMock, patch


# ── Fixtures ──────────────────────────────────────────────────────────────────

VECTOR_DIM = 384  # matches all-MiniLM-L6-v2 output dimension


def _make_embedder(seed: int = 42) -> MagicMock:
    """Return a mock embedder that produces deterministic unit vectors."""
    rng = random.Random(seed)

    def _embed(texts):
        return [[rng.gauss(0, 1) for _ in range(VECTOR_DIM)] for _ in texts]

    def _embed_query(text):
        return [rng.gauss(0, 1) for _ in range(VECTOR_DIM)]

    mock = MagicMock()
    mock.embed_documents.side_effect = _embed
    mock.embed_query.side_effect = _embed_query
    return mock


@pytest.fixture(scope="module")
def temp_collection():
    """
    Build a real ChromaDB collection in a temp directory from a handful of
    sample documents spanning three categories (tax, market, education).
    The embedding model is mocked with fixed-dimension random vectors.
    """
    import chromadb

    sample_docs = [
        # tax
        {"text": "Capital gains tax applies when you sell an asset for more than you paid.", "source": "09_capital_gains_taxes.md", "category": "tax"},
        {"text": "A Roth IRA uses after-tax contributions so withdrawals in retirement are tax-free.", "source": "08_retirement_accounts_401k_ira.md", "category": "tax"},
        {"text": "Tax-loss harvesting involves selling losing positions to offset capital gains.", "source": "23_tax_loss_harvesting.md", "category": "tax"},
        # market
        {"text": "Market cycles include expansion, peak, contraction, and trough phases.", "source": "14_market_cycles.md", "category": "market"},
        {"text": "The S&P 500 is a market-cap-weighted index of 500 large US companies.", "source": "25_sp500_and_market_indices.md", "category": "market"},
        # education
        {"text": "Diversification spreads investments across asset classes to reduce risk.", "source": "05_diversification.md", "category": "education"},
        {"text": "Compound interest means earning interest on both principal and accumulated interest.", "source": "07_compound_interest.md", "category": "education"},
    ]

    embedder = _make_embedder()

    with tempfile.TemporaryDirectory() as tmp_dir:
        client = chromadb.PersistentClient(path=tmp_dir)
        collection = client.get_or_create_collection(
            name="test_collection",
            metadata={"hnsw:space": "cosine"},
        )

        texts = [d["text"] for d in sample_docs]
        metadatas = [{"source": d["source"], "category": d["category"], "chunk_index": i}
                     for i, d in enumerate(sample_docs)]
        ids = [f"chunk_{i}" for i in range(len(sample_docs))]
        embeddings = embedder.embed_documents(texts)

        collection.add(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)
        yield collection, embedder


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestCategoryMetadataStorage:
    """Verify category metadata is stored correctly in ChromaDB."""

    def test_collection_has_all_documents(self, temp_collection):
        collection, _ = temp_collection
        assert collection.count() == 7

    def test_category_metadata_persisted(self, temp_collection):
        collection, _ = temp_collection
        results = collection.get(include=["metadatas"])
        categories = {m["category"] for m in results["metadatas"]}
        assert "tax" in categories
        assert "market" in categories
        assert "education" in categories

    def test_source_metadata_persisted(self, temp_collection):
        collection, _ = temp_collection
        results = collection.get(include=["metadatas"])
        sources = {m["source"] for m in results["metadatas"]}
        assert "09_capital_gains_taxes.md" in sources


class TestCategoryFilteredRetrieval:
    """ChromaDB where-filter scopes results to a single category."""

    def test_tax_filter_only_returns_tax_docs(self, temp_collection):
        collection, embedder = temp_collection
        query_vec = embedder.embed_query("capital gains and IRA")
        results = collection.query(
            query_embeddings=[query_vec],
            n_results=3,
            where={"category": "tax"},
            include=["metadatas", "documents", "distances"],
        )
        returned_categories = {m["category"] for m in results["metadatas"][0]}
        assert returned_categories == {"tax"}, f"Got unexpected categories: {returned_categories}"

    def test_market_filter_only_returns_market_docs(self, temp_collection):
        collection, embedder = temp_collection
        query_vec = embedder.embed_query("S&P 500 market cycles")
        results = collection.query(
            query_embeddings=[query_vec],
            n_results=2,
            where={"category": "market"},
            include=["metadatas"],
        )
        returned_categories = {m["category"] for m in results["metadatas"][0]}
        assert returned_categories == {"market"}

    def test_no_filter_returns_mixed_categories(self, temp_collection):
        collection, embedder = temp_collection
        query_vec = embedder.embed_query("investing basics")
        results = collection.query(
            query_embeddings=[query_vec],
            n_results=5,
            include=["metadatas"],
        )
        returned_categories = {m["category"] for m in results["metadatas"][0]}
        assert len(returned_categories) > 1


class TestRetrieverWithRealChroma:
    """Test src.rag.retriever functions against the real temp collection."""

    def test_retrieve_returns_correct_schema(self, temp_collection):
        collection, embedder = temp_collection
        with patch("src.rag.retriever._get_collection", return_value=collection), \
             patch("src.rag.retriever._get_embedder", return_value=embedder):
            from src.rag.retriever import retrieve
            results = retrieve("capital gains tax")
            assert len(results) > 0
            for item in results:
                assert "text" in item
                assert "source" in item
                assert "score" in item
                assert "category" in item

    def test_retrieve_scores_between_0_and_1(self, temp_collection):
        collection, embedder = temp_collection
        with patch("src.rag.retriever._get_collection", return_value=collection), \
             patch("src.rag.retriever._get_embedder", return_value=embedder):
            from src.rag.retriever import retrieve
            results = retrieve("retirement savings")
            for item in results:
                assert 0.0 <= item["score"] <= 1.0, f"Score out of range: {item['score']}"

    def test_category_filter_reduces_result_set(self, temp_collection):
        collection, embedder = temp_collection
        with patch("src.rag.retriever._get_collection", return_value=collection), \
             patch("src.rag.retriever._get_embedder", return_value=embedder):
            from src.rag.retriever import retrieve
            all_results = retrieve("investing", top_k=7)
            tax_results = retrieve("investing", top_k=7, category="tax")
            assert len(tax_results) <= len(all_results)
            for item in tax_results:
                assert item["category"] == "tax"

    def test_retrieve_with_sources_returns_deduplicated_names(self, temp_collection):
        collection, embedder = temp_collection
        with patch("src.rag.retriever._get_collection", return_value=collection), \
             patch("src.rag.retriever._get_embedder", return_value=embedder):
            from src.rag.retriever import retrieve_with_sources
            context, sources = retrieve_with_sources("capital gains Roth IRA", category="tax")
            assert isinstance(context, str)
            assert isinstance(sources, list)
            # No duplicates
            assert len(sources) == len(set(sources))

    def test_format_context_includes_source_labels(self, temp_collection):
        collection, embedder = temp_collection
        with patch("src.rag.retriever._get_collection", return_value=collection), \
             patch("src.rag.retriever._get_embedder", return_value=embedder):
            from src.rag.retriever import retrieve, format_context
            results = retrieve("capital gains", category="tax")
            formatted = format_context(results)
            assert "[Source" in formatted
            assert "relevance:" in formatted


class TestIngestCategoryMapping:
    """Verify the CATEGORY_MAP covers all 50 documents with correct assignments."""

    def test_category_map_covers_50_files(self):
        from src.rag.ingest import _get_category
        for i in range(1, 51):
            filename = f"{i:02d}_some_topic.md"
            cat = _get_category(filename)
            assert cat in {"education", "portfolio", "market", "tax", "planning"}, \
                f"File {filename} mapped to unknown category '{cat}'"

    def test_specific_tax_files_mapped_correctly(self):
        from src.rag.ingest import _get_category
        tax_files = [
            "09_capital_gains_taxes.md",
            "22_hsa_accounts.md",
            "23_tax_loss_harvesting.md",
            "46_tax_advantaged_strategies.md",
        ]
        for f in tax_files:
            assert _get_category(f) == "tax", f"{f} should be 'tax'"

    def test_specific_market_files_mapped_correctly(self):
        from src.rag.ingest import _get_category
        market_files = [
            "14_market_cycles.md",
            "16_sector_analysis.md",
            "25_sp500_and_market_indices.md",
            "34_technical_analysis_basics.md",
        ]
        for f in market_files:
            assert _get_category(f) == "market", f"{f} should be 'market'"

    def test_unknown_file_defaults_to_education(self):
        from src.rag.ingest import _get_category
        assert _get_category("99_mystery_topic.md") == "education"
