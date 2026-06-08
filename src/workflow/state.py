"""LangGraph state definition for the AI Finance Assistant."""
from __future__ import annotations

from typing import Annotated, Any, Optional

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class UserPreferences(TypedDict, total=False):
    risk_tolerance: str          # "conservative" | "moderate" | "aggressive"
    investment_horizon: str      # "short" | "medium" | "long"
    monthly_savings: float
    target_amount: float
    current_savings: float
    age: int


def _merge_agent_responses(left: dict[str, str], right: dict[str, str]) -> dict[str, str]:
    """
    Reducer for agent_responses — merges dicts from concurrent parallel agent nodes.
    Required because multiple agents run in parallel via Send() and each writes
    to agent_responses simultaneously; LangGraph needs a reducer to combine them.
    """
    return {**left, **right}


class FinanceState(TypedDict):
    # Full conversation history — add_messages reducer appends new messages
    messages: Annotated[list[BaseMessage], add_messages]

    # User-level context persisted across turns
    user_preferences: UserPreferences

    # Portfolio provided by user: [{"ticker": "AAPL", "allocation": 30.0}, ...]
    portfolio_context: list[dict[str, Any]]

    # Tickers the router/guardrails resolved for the current turn
    resolved_tickers: list[str]

    # Agents the router decided to invoke this turn
    active_agents: list[str]

    # Collected responses from each agent — uses merge reducer for parallel fan-out
    agent_responses: Annotated[dict[str, str], _merge_agent_responses]

    # RAG documents retrieved for this turn
    rag_context: str

    # Human-readable source names from RAG retrieval (for citation in responses)
    rag_sources: list[str]

    # Final synthesized answer ready to display
    final_response: str

    # Whether the input passed guardrails
    input_valid: bool

    # Guardrail error message (non-empty when input_valid is False)
    guardrail_error: str

    # Raw sanitized user input for the current turn
    current_input: str
