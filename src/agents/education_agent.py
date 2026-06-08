"""Finance Education Agent — explains financial concepts using RAG."""
from __future__ import annotations

from src.agents.base import build_conversation_context, invoke_agent
from src.utils.helpers import get_logger
from src.workflow.state import FinanceState

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are a knowledgeable and friendly financial education specialist.
Your mission is to make finance accessible and easy to understand for people of all knowledge levels.

Guidelines:
- Explain concepts clearly using simple language and helpful analogies.
- Define jargon when you use it.
- Provide concrete, real-world examples.
- Be encouraging — finance can feel intimidating, and your tone should be warm and supportive.
- When you use information from the provided knowledge base context, cite it inline
  using the format: (Source: <source name>). For example: "Dollar-cost averaging reduces
  timing risk (Source: Dollar Cost Averaging)."
- Always clarify that you're providing education, not personalized financial advice.
- Use structured formatting (bullet points, numbered lists) where it improves clarity.

You have access to a curated financial knowledge base. Use it to ground your responses
and always cite the source when you draw from it."""


def run(state: FinanceState) -> str:
    """Run the Finance Education Agent."""
    user_input = state.get("current_input", "")
    rag_context = state.get("rag_context", "")
    conversation = build_conversation_context(state)

    content_parts = [f"User Question: {user_input}"]

    if rag_context:
        content_parts.append(f"\n\nRelevant Knowledge Base Context:\n{rag_context}")

    if conversation:
        content_parts.append(f"\n\nRecent Conversation:\n{conversation}")

    content_parts.append(
        "\n\nProvide a clear, educational explanation. Use examples and analogies where helpful."
    )

    user_content = "\n".join(content_parts)

    try:
        return invoke_agent(SYSTEM_PROMPT, user_content)
    except Exception as exc:
        logger.error("Education agent failed: %s", exc)
        return "I encountered an error while preparing your financial education response. Please try again."
