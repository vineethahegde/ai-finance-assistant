"""Portfolio Analysis Agent — analyzes asset allocation, diversification, and risk."""
from __future__ import annotations

import json
from typing import Any

from src.agents.base import build_conversation_context, invoke_agent
from src.utils.helpers import get_logger
from src.workflow.state import FinanceState

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are a professional portfolio analyst with expertise in asset allocation,
diversification, and risk management.

When analyzing a portfolio:
1. Evaluate diversification across sectors, asset classes, and geographies.
2. Assess concentration risk (any single position > 20% is noteworthy).
3. Identify potential gaps or imbalances.
4. Estimate the overall risk profile (conservative / moderate / aggressive).
5. Provide actionable, balanced recommendations.
6. Reference the user's stated risk tolerance if provided.
7. Always add a disclaimer that this is educational analysis, not professional financial advice.

Format your response with clear sections:
- Portfolio Summary
- Diversification Analysis
- Risk Assessment
- Recommendations"""


def _format_portfolio(portfolio: list[dict[str, Any]]) -> str:
    """Convert portfolio list to readable text."""
    if not portfolio:
        return "No portfolio data provided."

    lines = ["Portfolio Holdings:"]
    total_alloc = sum(h.get("allocation", 0) for h in portfolio)
    for holding in portfolio:
        ticker = holding.get("ticker", "N/A")
        alloc = holding.get("allocation", 0)
        lines.append(f"  - {ticker}: {alloc:.1f}%")

    if abs(total_alloc - 100) > 0.1:
        lines.append(f"\n⚠️ Note: Total allocation is {total_alloc:.1f}% (should sum to 100%)")

    return "\n".join(lines)


def run(state: FinanceState) -> str:
    """Run the Portfolio Analysis Agent."""
    user_input = state.get("current_input", "")
    portfolio = state.get("portfolio_context", [])
    preferences = state.get("user_preferences", {})
    conversation = build_conversation_context(state)

    portfolio_text = _format_portfolio(portfolio)
    prefs_text = json.dumps(preferences, indent=2) if preferences else "Not provided"

    user_content = f"""User Question: {user_input}

{portfolio_text}

User Preferences: {prefs_text}

{f'Recent Conversation:{chr(10)}{conversation}' if conversation else ''}

Please provide a thorough portfolio analysis based on the above information."""

    try:
        return invoke_agent(SYSTEM_PROMPT, user_content)
    except Exception as exc:
        logger.error("Portfolio agent failed: %s", exc)
        return "I encountered an error during portfolio analysis. Please try again."
