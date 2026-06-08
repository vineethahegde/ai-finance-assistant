"""News Synthesizer Agent — summarizes financial news and contextualizes market events."""
from __future__ import annotations

from src.agents.base import build_conversation_context, invoke_agent
from src.tools.news_fetcher import format_news_summary, get_market_news
from src.utils.helpers import get_logger
from src.workflow.state import FinanceState

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are a sharp financial news analyst and journalist.
Your job is to synthesize financial headlines into clear, insightful summaries.

When summarizing financial news:
1. Identify the key themes and trends across multiple headlines.
2. Explain what the news means for regular investors in plain English.
3. Put events in broader market context.
4. Highlight potential impacts on specific sectors or assets.
5. Distinguish between short-term noise and longer-term trends.
6. Maintain journalistic objectivity — present facts, not opinions.
7. Note the recency and source credibility where possible.

Keep your summary concise but comprehensive."""


def run(state: FinanceState) -> str:
    """Run the News Synthesizer Agent."""
    user_input = state.get("current_input", "")
    resolved_tickers = state.get("resolved_tickers", [])
    conversation = build_conversation_context(state)

    # Determine what news to fetch
    if resolved_tickers:
        topic = resolved_tickers[0]
    else:
        topic = "market"

    news_items = get_market_news(topic, max_items=8)
    news_text = format_news_summary(news_items)

    user_content = f"""User Question: {user_input}

Recent Financial News (topic: {topic}):
{news_text}

{f'Recent Conversation:{chr(10)}{conversation}' if conversation else ''}

Please synthesize these news items into a coherent market narrative with actionable insights."""

    try:
        return invoke_agent(SYSTEM_PROMPT, user_content)
    except Exception as exc:
        logger.error("News agent failed: %s", exc)
        return "I encountered an error fetching news analysis. Please try again."
