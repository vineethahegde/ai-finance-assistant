"""Shared base helpers for all agents."""
from __future__ import annotations

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.core.config import get_settings
from src.utils.helpers import get_logger

logger = get_logger(__name__)
settings = get_settings()


def build_llm(temperature: float | None = None) -> ChatAnthropic:
    return ChatAnthropic(
        model=settings.llm_model,
        api_key=settings.anthropic_api_key,
        max_tokens=settings.llm_max_tokens,
        temperature=temperature if temperature is not None else settings.llm_temperature,
    )


@retry(
    retry=retry_if_exception_type(Exception),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    stop=stop_after_attempt(3),
    reraise=True,
)
def _invoke_with_retry(llm: ChatAnthropic, messages: list) -> str:
    """Call the LLM with automatic retry on transient failures."""
    response = llm.invoke(messages)
    return response.content.strip()


def invoke_agent(
    system_prompt: str,
    user_content: str,
    temperature: float | None = None,
) -> str:
    """
    Call Claude with a system prompt and user content, with retry on failure.
    Returns the model's text response.
    """
    llm = build_llm(temperature)
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_content),
    ]
    try:
        return _invoke_with_retry(llm, messages)
    except Exception as exc:
        logger.error("LLM invocation failed after retries: %s", exc)
        raise


def build_conversation_context(state: dict) -> str:
    """Extract recent conversation context (last 6 messages) as a string."""
    from langchain_core.messages import AIMessage, HumanMessage as HM

    msgs = state.get("messages", [])[-6:]
    lines = []
    for m in msgs:
        if isinstance(m, HM):
            lines.append(f"User: {m.content}")
        elif isinstance(m, AIMessage):
            lines.append(f"Assistant: {m.content[:300]}...")
    return "\n".join(lines)
