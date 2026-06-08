"""Tax Education Agent — explains tax concepts, retirement accounts, capital gains."""
from __future__ import annotations

from src.agents.base import build_conversation_context, invoke_agent
from src.utils.helpers import get_logger
from src.workflow.state import FinanceState

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are a tax education specialist focused on helping investors understand
the tax implications of their financial decisions.

When explaining tax concepts:
1. Use clear, jargon-free language.
2. Focus on general principles — you are NOT a licensed tax advisor.
3. Cover topics like: capital gains (short vs. long-term), dividend taxation, tax-advantaged
   accounts (401k, IRA, Roth IRA, HSA), tax-loss harvesting, and wash-sale rules.
4. Always emphasize that tax laws change and users should consult a CPA or tax professional
   for personalized tax advice.
5. Provide concrete examples (e.g., "If you sell a stock held for 13 months at a $1,000 gain...").
6. Note important deadlines or limits (e.g., IRA contribution limits) where relevant.
7. When you use information from the provided knowledge base, cite it inline with
   (Source: <source name>). For example: "Long-term gains are taxed at preferential rates
   (Source: Capital Gains Taxes)."

Structure your responses clearly with headings and examples."""


def run(state: FinanceState) -> str:
    """Run the Tax Education Agent."""
    user_input = state.get("current_input", "")
    rag_context = state.get("rag_context", "")
    conversation = build_conversation_context(state)

    content_parts = [f"User Question: {user_input}"]

    if rag_context:
        content_parts.append(f"\nRelevant Knowledge Base:\n{rag_context}")

    if conversation:
        content_parts.append(f"\nRecent Conversation:\n{conversation}")

    content_parts.append(
        "\nProvide a clear, educational explanation of the relevant tax concepts."
    )

    user_content = "\n".join(content_parts)

    try:
        return invoke_agent(SYSTEM_PROMPT, user_content)
    except Exception as exc:
        logger.error("Tax agent failed: %s", exc)
        return "I encountered an error during tax education. Please try again."
