"""Goal Planning Agent — savings projections, retirement, investment goal guidance."""
from __future__ import annotations

import json

from src.agents.base import build_conversation_context, invoke_agent
from src.utils.helpers import format_currency, get_logger
from src.workflow.state import FinanceState

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are a compassionate and knowledgeable financial planning advisor.
Your role is to help users understand their financial goals and the path to achieve them.

When helping with financial planning:
1. Acknowledge the user's goals and timeline empathetically.
2. Ask clarifying questions if key information (income, expenses, current savings) is missing.
3. Use the rule of 72, compound interest formulas, or simple projections to illustrate concepts.
4. Consider risk tolerance — conservative plans favor bonds/savings; aggressive plans favor equities.
5. Discuss realistic expectations — neither overly pessimistic nor overly optimistic.
6. Break large goals into manageable monthly milestones.
7. Suggest diversification strategies appropriate to the timeline.
8. When you use information from the provided knowledge base, cite it inline with
   (Source: <source name>). For example: "Retirement accounts offer tax advantages
   (Source: Retirement Accounts 401K Ira)."
9. Always remind users to consult a licensed financial advisor for personalized guidance.

Present calculations clearly with step-by-step reasoning."""


def _compute_projections(preferences: dict) -> str:
    """Compute simple savings projections based on user preferences."""
    monthly = preferences.get("monthly_savings", 0)
    target = preferences.get("target_amount", 0)
    current = preferences.get("current_savings", 0)
    risk = preferences.get("risk_tolerance", "moderate")
    horizon = preferences.get("investment_horizon", "medium")

    if not monthly or not target:
        return ""

    # Estimated annual returns by risk profile
    rate_map = {"conservative": 0.05, "moderate": 0.07, "aggressive": 0.10}
    annual_rate = rate_map.get(risk, 0.07)
    monthly_rate = annual_rate / 12

    # Compound savings projection (future value of annuity + current lump sum)
    lines = [f"**Savings Projection ({risk.title()} profile, ~{annual_rate*100:.0f}%/yr assumed):**"]

    for years in [5, 10, 20, 30]:
        n = years * 12
        if monthly_rate > 0:
            fv_annuity = monthly * ((1 + monthly_rate) ** n - 1) / monthly_rate
        else:
            fv_annuity = monthly * n
        fv_lump = current * (1 + annual_rate) ** years
        total_fv = fv_annuity + fv_lump
        lines.append(f"  - {years} years: {format_currency(total_fv)}")

    if target:
        # Months to reach target
        if monthly_rate > 0:
            import math
            try:
                n_months = math.log(1 + (target - current) * monthly_rate / monthly) / math.log(1 + monthly_rate)
                years_needed = n_months / 12
                lines.append(f"\n**Estimated time to reach {format_currency(target)}: ~{years_needed:.1f} years**")
            except (ValueError, ZeroDivisionError):
                pass

    return "\n".join(lines)


def run(state: FinanceState) -> str:
    """Run the Goal Planning Agent."""
    user_input = state.get("current_input", "")
    preferences = state.get("user_preferences", {})
    rag_context = state.get("rag_context", "")
    conversation = build_conversation_context(state)

    projections = _compute_projections(preferences)
    prefs_text = json.dumps(preferences, indent=2) if preferences else "Not yet provided"

    content_parts = [f"User Question: {user_input}"]
    content_parts.append(f"\nUser Financial Profile:\n{prefs_text}")

    if projections:
        content_parts.append(f"\nPre-computed Projections:\n{projections}")

    if rag_context:
        content_parts.append(f"\nRelevant Knowledge Base:\n{rag_context}")

    if conversation:
        content_parts.append(f"\nRecent Conversation:\n{conversation}")

    content_parts.append("\nProvide personalized, actionable financial planning guidance.")

    user_content = "\n".join(content_parts)

    try:
        return invoke_agent(SYSTEM_PROMPT, user_content)
    except Exception as exc:
        logger.error("Planning agent failed: %s", exc)
        return "I encountered an error during financial planning. Please try again."
