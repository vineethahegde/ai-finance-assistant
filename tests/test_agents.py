"""Tests for individual agent run() functions (mocked LLM)."""
from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch

from src.workflow.state import FinanceState


def _base_state(user_input: str = "Test question") -> FinanceState:
    from langchain_core.messages import HumanMessage
    return {
        "messages": [HumanMessage(content=user_input)],
        "user_preferences": {"risk_tolerance": "moderate"},
        "portfolio_context": [],
        "resolved_tickers": ["AAPL"],
        "active_agents": [],
        "agent_responses": {},
        "rag_context": "RAG context: stocks are ownership shares.",
        "rag_sources": [],
        "final_response": "",
        "input_valid": True,
        "guardrail_error": "",
        "current_input": user_input,
    }


MOCK_LLM_RESPONSE = "This is a mocked agent response for testing."


@pytest.fixture(autouse=True)
def mock_anthropic():
    """Mock the Anthropic LLM for all agent tests."""
    with patch("src.agents.base.build_llm") as mock_factory:
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = MagicMock(content=MOCK_LLM_RESPONSE)
        mock_factory.return_value = mock_llm
        yield mock_llm


class TestEducationAgent:
    def test_run_returns_string(self):
        from src.agents.education_agent import run
        state = _base_state("What is a stock?")
        result = run(state)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_run_uses_rag_context(self):
        from src.agents.education_agent import run
        state = _base_state("What is compound interest?")
        state["rag_context"] = "Compound interest is interest on interest."
        result = run(state)
        assert isinstance(result, str)

    def test_handles_llm_error_gracefully(self, mock_anthropic):
        mock_anthropic.invoke.side_effect = Exception("API error")
        from src.agents.education_agent import run
        state = _base_state("What is a bond?")
        result = run(state)
        assert isinstance(result, str)
        assert "error" in result.lower()


class TestPortfolioAgent:
    def test_run_returns_string(self):
        from src.agents.portfolio_agent import run
        state = _base_state("Analyze my portfolio")
        state["portfolio_context"] = [
            {"ticker": "AAPL", "allocation": 50.0},
            {"ticker": "BND", "allocation": 50.0},
        ]
        result = run(state)
        assert isinstance(result, str)

    def test_handles_empty_portfolio(self):
        from src.agents.portfolio_agent import run
        state = _base_state("Analyze my portfolio")
        state["portfolio_context"] = []
        result = run(state)
        assert isinstance(result, str)


class TestMarketAgent:
    def test_run_returns_string(self):
        with patch("src.agents.market_agent.get_stock_data") as mock_data:
            mock_data.return_value = {
                "ticker": "AAPL",
                "company_name": "Apple Inc.",
                "current_price": 175.0,
                "error": None,
                "sector": "Technology",
                "industry": "Consumer Electronics",
            }
            from src.agents.market_agent import run
            state = _base_state("What is Apple stock price?")
            state["resolved_tickers"] = ["AAPL"]
            result = run(state)
            assert isinstance(result, str)

    def test_handles_api_error(self):
        with patch("src.agents.market_agent.get_stock_data") as mock_data:
            mock_data.return_value = {"error": "API timeout", "ticker": "AAPL"}
            from src.agents.market_agent import run
            state = _base_state("Apple stock price?")
            result = run(state)
            assert isinstance(result, str)


class TestPlanningAgent:
    def test_run_returns_string(self):
        from src.agents.planning_agent import run
        state = _base_state("Help me plan for retirement")
        state["user_preferences"] = {
            "risk_tolerance": "moderate",
            "monthly_savings": 500,
            "target_amount": 1_000_000,
            "current_savings": 50_000,
        }
        result = run(state)
        assert isinstance(result, str)

    def test_handles_missing_preferences(self):
        from src.agents.planning_agent import run
        state = _base_state("How do I save for retirement?")
        state["user_preferences"] = {}
        result = run(state)
        assert isinstance(result, str)


class TestNewsAgent:
    def test_run_returns_string(self):
        with patch("src.agents.news_agent.get_market_news") as mock_news:
            mock_news.return_value = [
                {"title": "Markets rise on strong jobs data", "publisher": "Reuters", "published_at": "2024-01-01", "summary": ""}
            ]
            from src.agents.news_agent import run
            state = _base_state("What is happening in markets?")
            result = run(state)
            assert isinstance(result, str)

    def test_handles_empty_news(self):
        with patch("src.agents.news_agent.get_market_news") as mock_news:
            mock_news.return_value = []
            from src.agents.news_agent import run
            state = _base_state("Latest market news")
            result = run(state)
            assert isinstance(result, str)


class TestTaxAgent:
    def test_run_returns_string(self):
        from src.agents.tax_agent import run
        state = _base_state("What are capital gains taxes?")
        result = run(state)
        assert isinstance(result, str)

    def test_uses_rag_context(self):
        from src.agents.tax_agent import run
        state = _base_state("Explain Roth IRA")
        state["rag_context"] = "A Roth IRA uses after-tax contributions."
        result = run(state)
        assert isinstance(result, str)

    def test_handles_llm_error(self, mock_anthropic):
        mock_anthropic.invoke.side_effect = Exception("LLM down")
        from src.agents.tax_agent import run
        state = _base_state("HSA limits?")
        result = run(state)
        assert "error" in result.lower()


class TestComputeProjections:
    """Unit tests for the planning agent's compound-interest projection helper."""

    def _prefs(self, monthly=500, target=500_000, current=10_000, risk="moderate"):
        return {
            "monthly_savings": monthly,
            "target_amount": target,
            "current_savings": current,
            "risk_tolerance": risk,
        }

    def test_returns_empty_when_no_monthly(self):
        from src.agents.planning_agent import _compute_projections
        result = _compute_projections({"monthly_savings": 0, "target_amount": 100_000})
        assert result == ""

    def test_returns_empty_when_no_target(self):
        from src.agents.planning_agent import _compute_projections
        result = _compute_projections({"monthly_savings": 500, "target_amount": 0})
        assert result == ""

    def test_returns_string_with_projections(self):
        from src.agents.planning_agent import _compute_projections
        result = _compute_projections(self._prefs())
        assert isinstance(result, str)
        assert "5 years" in result
        assert "10 years" in result
        assert "20 years" in result
        assert "30 years" in result

    def test_aggressive_higher_than_conservative(self):
        from src.agents.planning_agent import _compute_projections
        import re

        def _extract_30yr(text):
            # Pull dollar amount from the "30 years: $..." line
            m = re.search(r"30 years:\s+\$([\d,]+)", text)
            return float(m.group(1).replace(",", "")) if m else 0

        cons = _extract_30yr(_compute_projections(self._prefs(risk="conservative")))
        agg  = _extract_30yr(_compute_projections(self._prefs(risk="aggressive")))
        assert agg > cons

    def test_time_to_goal_included(self):
        from src.agents.planning_agent import _compute_projections
        result = _compute_projections(self._prefs(monthly=1000, target=200_000, current=0))
        assert "years" in result.lower()

    def test_zero_current_savings(self):
        from src.agents.planning_agent import _compute_projections
        result = _compute_projections(self._prefs(current=0))
        assert isinstance(result, str)
        assert len(result) > 0

    def test_unknown_risk_defaults_to_moderate_rate(self):
        """Unknown risk profile should use the same 7% annual rate as moderate."""
        import re
        from src.agents.planning_agent import _compute_projections

        def _extract_5yr(text: str) -> float:
            m = re.search(r"5 years:\s+\$([\d,]+(?:\.\d+)?)", text)
            return float(m.group(1).replace(",", "")) if m else 0.0

        moderate_5yr = _extract_5yr(_compute_projections(self._prefs(risk="moderate")))
        unknown_5yr  = _extract_5yr(_compute_projections(self._prefs(risk="unknown_profile")))
        assert abs(moderate_5yr - unknown_5yr) < 0.01
