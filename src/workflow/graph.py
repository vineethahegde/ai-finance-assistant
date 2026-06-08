"""LangGraph StateGraph definition for the AI Finance Assistant."""
from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from src.agents.router import route
from src.core.config import get_settings
from src.core.guardrails import validate_input
from src.utils.helpers import get_logger
from src.workflow.state import FinanceState

logger = get_logger(__name__)
settings = get_settings()


# ──────────────────────────────────────────────────────────────────────────────
# Node: input guardrails
# ──────────────────────────────────────────────────────────────────────────────

def guardrail_node(state: FinanceState) -> dict:
    """Validate and sanitize user input. Short-circuit on failure."""
    last_human = next(
        (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        None,
    )
    raw_input = last_human.content if last_human else ""

    result = validate_input(raw_input)

    if not result.is_valid:
        logger.warning("Guardrail blocked input: %s", result.error_message)
        return {
            "input_valid": False,
            "guardrail_error": result.error_message,
            "current_input": raw_input,
            "resolved_tickers": [],
            "active_agents": [],
            "agent_responses": {},
            "rag_context": "",
            "rag_sources": [],
        }

    return {
        "input_valid": True,
        "guardrail_error": "",
        "current_input": result.sanitized_input,
        "resolved_tickers": result.resolved_tickers,
        "agent_responses": {},
        "rag_context": "",
        "rag_sources": [],
    }


# ──────────────────────────────────────────────────────────────────────────────
# Node: router
# ──────────────────────────────────────────────────────────────────────────────

def router_node(state: FinanceState) -> dict:
    """Classify intent, select agent(s), and pre-fetch RAG context if needed."""
    agents = route(state["current_input"])
    logger.info("Active agents for this turn: %s", agents)

    # Agents that use RAG (mapped to their domain category for filtered retrieval)
    RAG_CATEGORY: dict[str, str] = {
        "education": "education",
        "planning":  "planning",
        "tax":       "tax",
    }
    rag_agents_active = [a for a in agents if a in RAG_CATEGORY]

    rag_context = ""
    rag_sources: list[str] = []

    if rag_agents_active:
        try:
            from src.rag.retriever import retrieve_with_sources
            # Single RAG-agent → use its category filter for precision.
            # Multiple RAG-agents → broad search (no filter) so all share context.
            category = RAG_CATEGORY[rag_agents_active[0]] if len(rag_agents_active) == 1 else None
            rag_context, rag_sources = retrieve_with_sources(
                state["current_input"], category=category
            )
            logger.debug("RAG fetched %d sources (category=%s)", len(rag_sources), category)
        except Exception as exc:
            logger.warning("RAG retrieval failed in router: %s", exc)

    return {"active_agents": agents, "rag_context": rag_context, "rag_sources": rag_sources}


# ──────────────────────────────────────────────────────────────────────────────
# Fan-out: decide which agent nodes to Send() to
# ──────────────────────────────────────────────────────────────────────────────

def fan_out(state: FinanceState) -> list[Send]:
    """Return a Send() for each active agent so they run in parallel.
    Falls back to the education agent if no agents were selected.
    """
    agents = state.get("active_agents") or ["education"]
    return [Send(f"agent_{name}", state) for name in agents]


# ──────────────────────────────────────────────────────────────────────────────
# Node: response synthesizer
# ──────────────────────────────────────────────────────────────────────────────

def synthesizer_node(state: FinanceState) -> dict:
    """Merge all agent responses into a single final answer."""
    responses = state.get("agent_responses", {})

    if not responses:
        combined = "I'm sorry, I couldn't generate a response. Please try again."
    elif len(responses) == 1:
        combined = next(iter(responses.values()))
    else:
        parts = []
        for agent_name, response in responses.items():
            label = agent_name.replace("_", " ").title()
            parts.append(f"### {label} Insights\n{response}")
        combined = "\n\n".join(parts)

    # Append knowledge-base source attribution when RAG was used
    rag_sources: list[str] = state.get("rag_sources", [])
    sources_section = ""
    if rag_sources:
        bullet_list = "\n".join(f"- {s}" for s in rag_sources)
        sources_section = f"\n\n**📚 Knowledge Base Sources**\n{bullet_list}"

    final = f"{combined}{sources_section}\n\n---\n{settings.disclaimer}"

    return {
        "final_response": final,
        "messages": [AIMessage(content=final)],
    }


# ──────────────────────────────────────────────────────────────────────────────
# Guardrail routing: skip everything if input is invalid
# ──────────────────────────────────────────────────────────────────────────────

def after_guardrail(state: FinanceState) -> str:
    if not state.get("input_valid", True):
        return "blocked"
    return "route"


def blocked_node(state: FinanceState) -> dict:
    """Return the guardrail error as the final response."""
    error_msg = state.get("guardrail_error", "Invalid input.")
    final = f"⚠️ {error_msg}\n\n---\n{settings.disclaimer}"
    return {
        "final_response": final,
        "messages": [AIMessage(content=final)],
    }


# ──────────────────────────────────────────────────────────────────────────────
# Lazy agent-node imports (avoids circular imports at module load)
# ──────────────────────────────────────────────────────────────────────────────

def _get_agent_node(agent_name: str):
    """Dynamically import and return the run() function for an agent."""
    import importlib
    module = importlib.import_module(f"src.agents.{agent_name}_agent")
    return module.run


def _make_agent_node(agent_name: str):
    """Return a LangGraph node function that calls the agent's run().
    Each node returns only its own {agent_name: response} entry.
    The _merge_agent_responses reducer in FinanceState merges concurrent writes.
    """
    def node(state: FinanceState) -> dict:
        try:
            runner = _get_agent_node(agent_name)
            response = runner(state)
            return {"agent_responses": {agent_name: response}}
        except Exception as exc:
            logger.error("Agent '%s' failed: %s", agent_name, exc)
            return {
                "agent_responses": {
                    agent_name: "I encountered an error while processing your request. Please try again.",
                }
            }
    node.__name__ = f"agent_{agent_name}"
    return node


# ──────────────────────────────────────────────────────────────────────────────
# Build and compile the graph
# ──────────────────────────────────────────────────────────────────────────────

AGENT_NAMES = ["education", "portfolio", "market", "planning", "news", "tax"]


def build_graph():
    """Construct and compile the LangGraph StateGraph."""
    graph = StateGraph(FinanceState)

    # Core nodes
    graph.add_node("guardrail", guardrail_node)
    graph.add_node("router", router_node)
    graph.add_node("blocked", blocked_node)
    graph.add_node("synthesizer", synthesizer_node)

    # One node per agent
    for name in AGENT_NAMES:
        graph.add_node(f"agent_{name}", _make_agent_node(name))

    # Edges
    graph.add_edge(START, "guardrail")

    # After guardrail: either short-circuit to blocked or proceed to router
    graph.add_conditional_edges(
        "guardrail",
        after_guardrail,
        {"blocked": "blocked", "route": "router"},
    )

    # blocked → END
    graph.add_edge("blocked", END)

    # After router: fan out to selected agent nodes in parallel
    graph.add_conditional_edges("router", fan_out, [f"agent_{n}" for n in AGENT_NAMES])

    # All agent nodes → synthesizer
    for name in AGENT_NAMES:
        graph.add_edge(f"agent_{name}", "synthesizer")

    graph.add_edge("synthesizer", END)

    return graph.compile()


def get_graph():
    """Build and return the compiled LangGraph (rebuilt each process start)."""
    return build_graph()
