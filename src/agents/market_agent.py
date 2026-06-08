"""Market Analysis Agent — fetches live data and summarizes market trends."""
from __future__ import annotations

from src.agents.base import build_conversation_context, invoke_agent
from src.tools.market_data import format_stock_summary, get_stock_data
from src.utils.helpers import get_logger
from src.workflow.state import FinanceState

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are a professional market analyst with deep expertise in equity markets,
stock valuation, and market trends.

When analyzing a stock or market query:
1. Interpret the provided real-time market data accurately.
2. Explain what the numbers mean in plain English.
3. Contextualize price movements relative to historical performance.
4. Discuss relevant fundamental metrics (P/E, market cap, beta, dividend yield).
5. Summarize any recent news and its potential market impact.
6. Provide a balanced perspective — avoid giving explicit buy/sell recommendations.
7. Always clarify this is educational market analysis, not investment advice.

Use the market data provided to ground your response in facts."""


def run(state: FinanceState) -> str:
    """Run the Market Analysis Agent."""
    user_input = state.get("current_input", "")
    resolved_tickers = state.get("resolved_tickers", [])
    conversation = build_conversation_context(state)

    # Collect market data for all resolved tickers (max 3 to avoid slowness)
    market_data_sections = []

    if resolved_tickers:
        for ticker in resolved_tickers[:3]:
            data = get_stock_data(ticker)
            summary = format_stock_summary(data)
            market_data_sections.append(summary)
    else:
        # Try to extract ticker/company from the raw query
        data = get_stock_data(user_input.split()[0] if user_input else "SPY")
        summary = format_stock_summary(data)
        market_data_sections.append(summary)

    market_data_text = "\n\n---\n\n".join(market_data_sections) if market_data_sections else "No market data available."

    user_content = f"""User Question: {user_input}

Real-Time Market Data:
{market_data_text}

{f'Recent Conversation:{chr(10)}{conversation}' if conversation else ''}

Please analyze this market data and provide insights."""

    try:
        return invoke_agent(SYSTEM_PROMPT, user_content)
    except Exception as exc:
        logger.error("Market agent failed: %s", exc)
        return "I encountered an error fetching market analysis. Please try again."
