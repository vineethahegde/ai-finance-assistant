"""Router agent — classifies user intent and selects which agent(s) to invoke."""
from __future__ import annotations

import json
import re

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage

from src.core.config import get_settings
from src.utils.helpers import get_logger

logger = get_logger(__name__)
settings = get_settings()

AGENT_NAMES = [
    "education",
    "portfolio",
    "market",
    "planning",
    "news",
    "tax",
]

ROUTER_SYSTEM_PROMPT = """You are the routing intelligence of an AI Finance Assistant.
Your ONLY job is to analyze the user's query and decide which specialized agent(s) should handle it.

Available agents:
- education   : financial concepts, definitions, investing basics, beginner questions
- portfolio   : analyzing stock/ETF portfolios, diversification, asset allocation, risk assessment
- market      : live stock prices, company data, market trends, stock analysis (ticker or company name)
- planning    : savings goals, retirement planning, investment timelines, monthly savings calculations
- news        : financial news, market events, recent headlines, economic updates
- tax         : tax concepts, capital gains, retirement accounts (401k, IRA, Roth), tax strategies

Rules:
1. Select ONE or MORE agents if the query spans multiple domains.
2. Return a JSON object with key "agents" containing a list of agent names.
3. Only use names from the list above. Maximum 3 agents per query.
4. If the query is purely conversational / greeting, select ["education"] as default.

Examples:
- "What is a P/E ratio?" → {"agents": ["education"]}
- "What is a P/E ratio and how do I use it to evaluate or value stocks?" → {"agents": ["education"]}
- "Explain dollar-cost averaging and how to apply it" → {"agents": ["education"]}
- "What is Apple's stock price and should I add it to my portfolio?" → {"agents": ["market", "portfolio"]}
- "How do I plan for retirement and what are the tax implications?" → {"agents": ["planning", "tax"]}
- "Show me TSLA news and latest price" → {"agents": ["news", "market"]}

Important: If the query asks "what is X" or "how does X work" or "how do I use X" where X is a financial concept, select ONLY ["education"] — even if the concept relates to stocks or markets. Only select "market" when the user asks for live data, a specific company/ticker, or current prices.

Return ONLY valid JSON. No explanation."""


def build_router_llm() -> ChatAnthropic:
    return ChatAnthropic(
        model=settings.llm_model,
        api_key=settings.anthropic_api_key,
        max_tokens=256,
        temperature=0,
    )


_router_llm: ChatAnthropic | None = None


def get_router_llm() -> ChatAnthropic:
    global _router_llm
    if _router_llm is None:
        _router_llm = build_router_llm()
    return _router_llm


def route(user_query: str) -> list[str]:
    """
    Given a user query, return a list of agent names to invoke.
    Falls back to ["education"] on any error.
    """
    llm = get_router_llm()
    messages = [
        SystemMessage(content=ROUTER_SYSTEM_PROMPT),
        HumanMessage(content=f"User query: {user_query}"),
    ]
    try:
        response = llm.invoke(messages)
        raw = response.content.strip()
        # Extract JSON even if the model wraps it in markdown
        json_match = re.search(r"\{.*\}", raw, re.DOTALL)
        if json_match:
            parsed = json.loads(json_match.group())
            agents = parsed.get("agents", [])
            valid = [a for a in agents if a in AGENT_NAMES]
            if valid:
                logger.info("Router selected agents: %s", valid)
                return valid[:3]  # enforce max 3
    except Exception as exc:
        logger.warning("Router LLM failed: %s — falling back to education", exc)

    return ["education"]
