"""Tests for LangGraph workflow routing logic."""
from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch

from src.agents.router import route, AGENT_NAMES
from src.workflow.state import FinanceState
from src.workflow.graph import (
    guardrail_node, blocked_node, synthesizer_node, after_guardrail,
    router_node, fan_out, build_graph, AGENT_NAMES as GRAPH_AGENT_NAMES,
)


class TestRouter:
    def test_returns_list(self):
        with patch("src.agents.router.get_router_llm") as mock_llm_factory:
            mock_llm = MagicMock()
            mock_llm.invoke.return_value = MagicMock(content='{"agents": ["education"]}')
            mock_llm_factory.return_value = mock_llm
            result = route("What is a stock?")
            assert isinstance(result, list)

    def test_returns_valid_agent_names(self):
        with patch("src.agents.router.get_router_llm") as mock_llm_factory:
            mock_llm = MagicMock()
            mock_llm.invoke.return_value = MagicMock(content='{"agents": ["market", "portfolio"]}')
            mock_llm_factory.return_value = mock_llm
            result = route("Analyze my Apple stock portfolio")
            for agent in result:
                assert agent in AGENT_NAMES

    def test_max_three_agents(self):
        with patch("src.agents.router.get_router_llm") as mock_llm_factory:
            mock_llm = MagicMock()
            mock_llm.invoke.return_value = MagicMock(
                content='{"agents": ["education", "market", "portfolio", "planning", "tax"]}'
            )
            mock_llm_factory.return_value = mock_llm
            result = route("everything about finance")
            assert len(result) <= 3

    def test_falls_back_on_error(self):
        with patch("src.agents.router.get_router_llm") as mock_llm_factory:
            mock_llm = MagicMock()
            mock_llm.invoke.side_effect = Exception("API error")
            mock_llm_factory.return_value = mock_llm
            result = route("What is a stock?")
            assert result == ["education"]

    def test_falls_back_on_invalid_json(self):
        with patch("src.agents.router.get_router_llm") as mock_llm_factory:
            mock_llm = MagicMock()
            mock_llm.invoke.return_value = MagicMock(content="I cannot help with that")
            mock_llm_factory.return_value = mock_llm
            result = route("...")
            assert result == ["education"]


class TestGuardrailNode:
    def _make_state(self, msg: str) -> FinanceState:
        from langchain_core.messages import HumanMessage
        return {
            "messages": [HumanMessage(content=msg)],
            "user_preferences": {},
            "portfolio_context": [],
            "resolved_tickers": [],
            "active_agents": [],
            "agent_responses": {},
            "rag_context": "",
            "final_response": "",
            "input_valid": True,
            "guardrail_error": "",
            "current_input": "",
        }

    def test_valid_input_passes(self):
        state = self._make_state("What is a stock?")
        result = guardrail_node(state)
        assert result["input_valid"] is True
        assert result["guardrail_error"] == ""

    def test_too_short_blocked(self):
        state = self._make_state("hi")
        result = guardrail_node(state)
        assert result["input_valid"] is False
        assert len(result["guardrail_error"]) > 0

    def test_blocked_content_rejected(self):
        state = self._make_state("How to do market manipulation and fraud?")
        result = guardrail_node(state)
        assert result["input_valid"] is False


class TestAfterGuardrail:
    def test_routes_to_blocked_when_invalid(self):
        state = {"input_valid": False}
        assert after_guardrail(state) == "blocked"

    def test_routes_to_route_when_valid(self):
        state = {"input_valid": True}
        assert after_guardrail(state) == "route"


class TestSynthesizerNode:
    def _make_state(self, agent_responses: dict) -> dict:
        return {
            "messages": [],
            "agent_responses": agent_responses,
            "user_preferences": {},
            "portfolio_context": [],
            "resolved_tickers": [],
            "active_agents": [],
            "rag_context": "",
            "final_response": "",
            "input_valid": True,
            "guardrail_error": "",
            "current_input": "test",
        }

    def test_single_agent_response_used_directly(self):
        state = self._make_state({"education": "Stocks are ownership shares."})
        result = synthesizer_node(state)
        assert "Stocks are ownership shares." in result["final_response"]

    def test_multiple_agents_get_headers(self):
        state = self._make_state({
            "market": "Price is $150.",
            "planning": "Save $500/month.",
        })
        result = synthesizer_node(state)
        assert "Market Insights" in result["final_response"]
        assert "Planning Insights" in result["final_response"]

    def test_disclaimer_always_appended(self):
        state = self._make_state({"education": "Test response."})
        result = synthesizer_node(state)
        assert "Disclaimer" in result["final_response"] or "disclaimer" in result["final_response"].lower()

    def test_empty_responses_handled(self):
        state = self._make_state({})
        result = synthesizer_node(state)
        assert isinstance(result["final_response"], str)
        assert len(result["final_response"]) > 0

    def test_sources_appended_when_present(self):
        state = self._make_state({"education": "Stocks are shares."})
        state["rag_sources"] = ["Stocks Basics", "What Is Investing"]
        result = synthesizer_node(state)
        assert "Knowledge Base Sources" in result["final_response"]
        assert "Stocks Basics" in result["final_response"]
        assert "What Is Investing" in result["final_response"]

    def test_no_sources_section_when_empty(self):
        state = self._make_state({"education": "Bonds are debt."})
        state["rag_sources"] = []
        result = synthesizer_node(state)
        assert "Knowledge Base Sources" not in result["final_response"]

    def test_ai_message_added_to_messages(self):
        from langchain_core.messages import AIMessage
        state = self._make_state({"education": "Test."})
        result = synthesizer_node(state)
        assert any(isinstance(m, AIMessage) for m in result["messages"])


class TestFanOut:
    def _state_with_agents(self, agents: list[str]) -> dict:
        from langchain_core.messages import HumanMessage
        return {
            "messages": [HumanMessage(content="test")],
            "active_agents": agents,
            "user_preferences": {},
            "portfolio_context": [],
            "resolved_tickers": [],
            "agent_responses": {},
            "rag_context": "",
            "rag_sources": [],
            "final_response": "",
            "input_valid": True,
            "guardrail_error": "",
            "current_input": "test",
        }

    def test_returns_list_of_sends(self):
        from langgraph.types import Send
        state = self._state_with_agents(["education", "market"])
        result = fan_out(state)
        assert isinstance(result, list)
        assert all(isinstance(s, Send) for s in result)

    def test_one_send_per_agent(self):
        state = self._state_with_agents(["education", "market", "tax"])
        result = fan_out(state)
        assert len(result) == 3

    def test_send_targets_correct_node(self):
        state = self._state_with_agents(["portfolio"])
        result = fan_out(state)
        assert result[0].node == "agent_portfolio"

    def test_empty_agents_falls_back_to_education(self):
        state = self._state_with_agents([])
        result = fan_out(state)
        assert len(result) == 1
        assert result[0].node == "agent_education"


class TestRouterNode:
    def _make_state(self, user_input: str) -> dict:
        from langchain_core.messages import HumanMessage
        return {
            "messages": [HumanMessage(content=user_input)],
            "user_preferences": {},
            "portfolio_context": [],
            "resolved_tickers": [],
            "active_agents": [],
            "agent_responses": {},
            "rag_context": "",
            "rag_sources": [],
            "final_response": "",
            "input_valid": True,
            "guardrail_error": "",
            "current_input": user_input,
        }

    def test_sets_active_agents(self):
        with patch("src.workflow.graph.route") as mock_route:
            mock_route.return_value = ["education"]
            state = self._make_state("What is a stock?")
            result = router_node(state)
            assert "active_agents" in result
            assert result["active_agents"] == ["education"]

    def test_fetches_rag_for_education(self):
        with patch("src.workflow.graph.route") as mock_route, \
             patch("src.rag.retriever.retrieve_with_sources") as mock_rag:
            mock_route.return_value = ["education"]
            mock_rag.return_value = ("Some context.", ["Stocks Basics"])
            state = self._make_state("What is compound interest?")
            result = router_node(state)
            assert result["rag_context"] == "Some context."
            assert result["rag_sources"] == ["Stocks Basics"]

    def test_no_rag_for_market_agent(self):
        with patch("src.workflow.graph.route") as mock_route:
            mock_route.return_value = ["market"]
            state = self._make_state("What is the AAPL price?")
            result = router_node(state)
            assert result["rag_context"] == ""
            assert result["rag_sources"] == []

    def test_rag_failure_handled_gracefully(self):
        with patch("src.workflow.graph.route") as mock_route, \
             patch("src.rag.retriever.retrieve_with_sources") as mock_rag:
            mock_route.return_value = ["tax"]
            mock_rag.side_effect = Exception("ChromaDB unavailable")
            state = self._make_state("Capital gains tax?")
            result = router_node(state)
            assert result["rag_context"] == ""
            assert result["active_agents"] == ["tax"]

    def test_multi_rag_agents_no_category_filter(self):
        """When multiple RAG agents are active, category filter should be None."""
        with patch("src.workflow.graph.route") as mock_route, \
             patch("src.rag.retriever.retrieve_with_sources") as mock_rag:
            mock_route.return_value = ["education", "tax"]
            mock_rag.return_value = ("context", ["source"])
            state = self._make_state("Tax on dividends — explain it simply")
            router_node(state)
            # Called with category=None (broad search)
            _, call_kwargs = mock_rag.call_args
            assert call_kwargs.get("category") is None


class TestBuildGraph:
    def test_graph_compiles_without_error(self):
        graph = build_graph()
        assert graph is not None

    def test_graph_has_all_agent_nodes(self):
        graph = build_graph()
        node_names = set(graph.nodes.keys())
        for name in GRAPH_AGENT_NAMES:
            assert f"agent_{name}" in node_names

    def test_graph_has_core_nodes(self):
        graph = build_graph()
        node_names = set(graph.nodes.keys())
        for node in ("guardrail", "router", "blocked", "synthesizer"):
            assert node in node_names


class TestBlockedNode:
    def test_blocked_node_returns_error_message(self):
        state = {
            "messages": [],
            "guardrail_error": "Content not allowed.",
            "input_valid": False,
            "user_preferences": {}, "portfolio_context": [], "resolved_tickers": [],
            "active_agents": [], "agent_responses": {}, "rag_context": "",
            "rag_sources": [], "final_response": "", "current_input": "",
        }
        result = blocked_node(state)
        assert "Content not allowed." in result["final_response"]
        assert "⚠️" in result["final_response"]

    def test_blocked_node_appends_disclaimer(self):
        state = {
            "messages": [], "guardrail_error": "Blocked.",
            "input_valid": False, "user_preferences": {}, "portfolio_context": [],
            "resolved_tickers": [], "active_agents": [], "agent_responses": {},
            "rag_context": "", "rag_sources": [], "final_response": "", "current_input": "",
        }
        result = blocked_node(state)
        assert "disclaimer" in result["final_response"].lower() or "---" in result["final_response"]
