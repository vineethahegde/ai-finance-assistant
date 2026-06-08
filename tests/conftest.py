"""Shared pytest configuration and fixtures."""
from __future__ import annotations

import os
import pytest


@pytest.fixture(autouse=True, scope="session")
def mock_env_vars():
    """Set minimal environment variables so config.py doesn't fail during tests."""
    os.environ.setdefault("ANTHROPIC_API_KEY", "test-key-for-testing")
    os.environ.setdefault("LANGCHAIN_API_KEY", "test-langsmith-key")
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")
    os.environ.setdefault("LANGCHAIN_PROJECT", "ai-finance-assistant-test")


def make_state(
    user_input: str = "Test question",
    rag_context: str = "",
    rag_sources: list | None = None,
    agent_responses: dict | None = None,
    active_agents: list | None = None,
    portfolio_context: list | None = None,
    resolved_tickers: list | None = None,
    user_preferences: dict | None = None,
    input_valid: bool = True,
    guardrail_error: str = "",
):
    """Factory for a fully-populated FinanceState dict for use in tests."""
    from langchain_core.messages import HumanMessage
    return {
        "messages": [HumanMessage(content=user_input)],
        "user_preferences": user_preferences or {"risk_tolerance": "moderate"},
        "portfolio_context": portfolio_context or [],
        "resolved_tickers": resolved_tickers or [],
        "active_agents": active_agents or [],
        "agent_responses": agent_responses or {},
        "rag_context": rag_context,
        "rag_sources": rag_sources or [],
        "final_response": "",
        "input_valid": input_valid,
        "guardrail_error": guardrail_error,
        "current_input": user_input,
    }
