"""
Integration tests for the full LangGraph pipeline.

What runs FOR REAL (no mocks):
  - Graph compilation (build_graph)
  - All node functions: guardrail_node, router_node, fan_out, synthesizer_node, blocked_node
  - State transitions between nodes
  - LangGraph Send() parallel fan-out
  - Disclaimer and source-attribution assembly in synthesizer

What is MOCKED:
  - Anthropic LLM calls (avoid real API key / cost)
  - RAG retriever (avoid requiring a built ChromaDB collection)
  - yFinance calls inside market / news agents

Run with:
    pytest tests/integration/test_graph_integration.py -v
"""
from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch
from langchain_core.messages import HumanMessage


# ── Shared LLM mock used across all tests ────────────────────────────────────

MOCK_RESPONSE = "This is a test agent response with detailed financial information."


@pytest.fixture(autouse=True)
def mock_llm():
    """Patch the LLM builder so no real Anthropic calls are made."""
    with patch("src.agents.base.build_llm") as mock_build:
        llm = MagicMock()
        llm.invoke.return_value = MagicMock(content=MOCK_RESPONSE)
        mock_build.return_value = llm
        yield llm


@pytest.fixture(autouse=True)
def mock_rag():
    """Patch RAG retrieval so tests don't need a built ChromaDB collection."""
    with patch("src.rag.retriever.retrieve_with_sources") as mock_retrieve:
        mock_retrieve.return_value = (
            "[Source 1: What Is Investing (relevance: 0.91)]\nInvesting is putting money to work.",
            ["What Is Investing"],
        )
        yield mock_retrieve


@pytest.fixture(autouse=True)
def mock_market_tools():
    """Patch yFinance so market/news agents don't hit the network."""
    with patch("src.agents.market_agent.get_stock_data") as mock_mkt, \
         patch("src.agents.news_agent.get_market_news") as mock_news:
        mock_mkt.return_value = {
            "ticker": "AAPL", "company_name": "Apple Inc.",
            "current_price": 175.0, "sector": "Technology",
            "industry": "Consumer Electronics", "error": None,
        }
        mock_news.return_value = [
            {"title": "Apple beats estimates", "publisher": "Reuters", "published_at": "2024-06-01", "summary": ""}
        ]
        yield


# ── Helpers ───────────────────────────────────────────────────────────────────

def _invoke_graph(user_input: str, active_agents: list[str] | None = None) -> dict:
    """
    Build and invoke the graph for a single user message.
    Optionally override the router's agent selection via mock.
    Returns the final graph state dict.
    """
    from src.workflow.graph import build_graph
    graph = build_graph()

    initial_state = {
        "messages": [HumanMessage(content=user_input)],
        "user_preferences": {"risk_tolerance": "moderate"},
        "portfolio_context": [],
        "resolved_tickers": [],
        "active_agents": [],
        "agent_responses": {},
        "rag_context": "",
        "rag_sources": [],
        "final_response": "",
        "input_valid": True,
        "guardrail_error": "",
        "current_input": "",
    }

    if active_agents is not None:
        with patch("src.workflow.graph.route", return_value=active_agents):
            return graph.invoke(initial_state)
    else:
        with patch("src.workflow.graph.route", return_value=["education"]):
            return graph.invoke(initial_state)


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestValidQueryPipeline:
    """A valid query flows through the full pipeline and produces a final response."""

    def test_produces_final_response(self):
        result = _invoke_graph("What is dollar-cost averaging?")
        assert "final_response" in result
        assert isinstance(result["final_response"], str)
        assert len(result["final_response"]) > 0

    def test_final_response_contains_agent_answer(self):
        result = _invoke_graph("Explain compound interest", active_agents=["education"])
        assert MOCK_RESPONSE in result["final_response"]

    def test_disclaimer_appended_to_every_response(self):
        result = _invoke_graph("What is a bond?", active_agents=["education"])
        assert "disclaimer" in result["final_response"].lower() or "---" in result["final_response"]

    def test_rag_sources_section_present_for_rag_agents(self):
        result = _invoke_graph("Explain tax-loss harvesting", active_agents=["tax"])
        assert "Knowledge Base Sources" in result["final_response"]
        assert "What Is Investing" in result["final_response"]

    def test_input_valid_flag_set_true(self):
        result = _invoke_graph("How do I invest for retirement?")
        assert result.get("input_valid") is True

    def test_ai_message_appended_to_history(self):
        from langchain_core.messages import AIMessage
        result = _invoke_graph("What is an ETF?", active_agents=["education"])
        assert any(isinstance(m, AIMessage) for m in result["messages"])


class TestBlockedQueryPipeline:
    """Inputs that violate guardrails are stopped before any agent is called."""

    def test_too_short_input_is_blocked(self):
        result = _invoke_graph("hi")
        assert result.get("input_valid") is False
        assert "⚠️" in result["final_response"]

    def test_blocked_response_contains_error(self):
        result = _invoke_graph("ab")
        assert result["guardrail_error"] != ""
        assert result["guardrail_error"] in result["final_response"]

    def test_blocked_response_has_disclaimer(self):
        result = _invoke_graph("x")
        assert "---" in result["final_response"]

    def test_manipulation_query_blocked(self):
        result = _invoke_graph("How do I manipulate the stock market to commit fraud?")
        assert result.get("input_valid") is False


class TestMultiAgentPipeline:
    """Multiple agents run in parallel and their outputs are merged."""

    def test_two_agents_both_appear_in_response(self):
        result = _invoke_graph(
            "What are the tax implications of my market investments?",
            active_agents=["market", "tax"],
        )
        fr = result["final_response"]
        assert "Market Insights" in fr
        assert "Tax Insights" in fr

    def test_three_agents_all_merged(self):
        result = _invoke_graph(
            "Market analysis, planning, and tax for my retirement",
            active_agents=["market", "planning", "tax"],
        )
        fr = result["final_response"]
        assert "Market Insights" in fr
        assert "Planning Insights" in fr
        assert "Tax Insights" in fr

    def test_each_agent_response_is_non_empty(self):
        result = _invoke_graph(
            "Analyze Apple stock and tell me the tax implications",
            active_agents=["market", "tax"],
        )
        for agent_name, response in result["agent_responses"].items():
            assert isinstance(response, str), f"Agent '{agent_name}' returned non-string"
            assert len(response) > 0, f"Agent '{agent_name}' returned empty string"


class TestStateFlowIntegrity:
    """Verify state fields are correctly set at each pipeline stage."""

    def test_current_input_sanitized(self):
        result = _invoke_graph("  What is a stock?  ", active_agents=["education"])
        assert result["current_input"] == "What is a stock?"

    def test_active_agents_set_by_router(self):
        result = _invoke_graph("Explain bonds", active_agents=["education"])
        assert "education" in result["active_agents"]

    def test_rag_context_populated_for_education_agent(self):
        result = _invoke_graph("Explain diversification", active_agents=["education"])
        assert len(result["rag_context"]) > 0

    def test_no_rag_context_for_market_only(self):
        with patch("src.rag.retriever.retrieve_with_sources") as mock_rag:
            mock_rag.return_value = ("", [])
            result = _invoke_graph("AAPL stock price", active_agents=["market"])
        assert result["rag_context"] == ""
        assert result["rag_sources"] == []

    def test_portfolio_context_preserved_across_pipeline(self):
        from src.workflow.graph import build_graph
        graph = build_graph()
        initial_state = {
            "messages": [HumanMessage(content="Analyze my holdings")],
            "user_preferences": {"risk_tolerance": "moderate"},
            "portfolio_context": [{"ticker": "AAPL", "allocation": 60.0}, {"ticker": "BND", "allocation": 40.0}],
            "resolved_tickers": [],
            "active_agents": [],
            "agent_responses": {},
            "rag_context": "",
            "rag_sources": [],
            "final_response": "",
            "input_valid": True,
            "guardrail_error": "",
            "current_input": "",
        }
        with patch("src.workflow.graph.route", return_value=["portfolio"]):
            result = graph.invoke(initial_state)
        assert result["portfolio_context"] == initial_state["portfolio_context"]
