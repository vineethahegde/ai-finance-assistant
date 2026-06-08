"""Streamlit AI Finance Assistant — main application."""
from __future__ import annotations

import sys
import time
from pathlib import Path

# Ensure project root is on sys.path regardless of how Streamlit is launched
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from langchain_core.messages import HumanMessage

from src.core.config import get_settings
from src.utils.helpers import get_logger
from src.workflow.graph import get_graph
from src.workflow.state import FinanceState

settings = get_settings()
logger = get_logger(__name__)


@st.cache_resource(show_spinner="Building knowledge base (first run only)…")
def _init_rag() -> None:
    """Build ChromaDB index on first startup. Cached so it only runs once per process."""
    try:
        from src.rag.ingest import get_or_build_collection
        collection = get_or_build_collection()
        logger.info("ChromaDB ready — %d chunks indexed.", collection.count())
    except Exception as exc:
        logger.warning("RAG initialization failed (app will work without it): %s", exc)


_init_rag()

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FinanceAI",
    page_icon="💹",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Design system — injected once at the top
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">

    <style>
    /* ═══════════════════════════════════════════════════════════════
       DESIGN TOKENS
       --bg-page      : main page background
       --bg-raised    : slightly raised surface (cards, inputs)
       --bg-overlay   : dropdowns, popovers
       --border       : subtle dividers
       --border-focus : input focus ring
       --text-primary : headings, values
       --text-secondary: labels, captions
       --text-muted   : placeholder, helper text
       --accent       : primary blue
    ═══════════════════════════════════════════════════════════════ */
    :root {
        --bg-page:       #0d1117;
        --bg-raised:     #161b22;
        --bg-overlay:    #1c2128;
        --border:        #30363d;
        --border-subtle: #21262d;
        --border-focus:  #58a6ff;
        --text-primary:  #e6edf3;
        --text-secondary:#b1bac4;
        --text-muted:    #848d97;
        --accent:        #58a6ff;
        --green:         #3fb950;
        --red:           #f85149;
        --yellow:        #e3b341;
        --purple:        #d2a8ff;
        --orange:        #f0883e;
    }

    /* ── Base ───────────────────────────────────────────────────── */
    html, body, [class*="css"], .stApp {
        font-family: 'Inter', sans-serif !important;
        color: var(--text-primary) !important;
        background-color: var(--bg-page) !important;
    }

    /* Hide Streamlit chrome */
    #MainMenu, footer, header { visibility: hidden; }
    .block-container { padding-top: 1.2rem !important; padding-bottom: 2rem !important; }

    /* ── Global text & label overrides ─────────────────────────── */
    /* Widget labels */
    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] label,
    label { color: var(--text-secondary) !important; font-size: 0.85rem !important; }

    /* General paragraph / markdown text */
    .stMarkdown p, .stMarkdown li, .stMarkdown td { color: var(--text-primary) !important; }

    /* Captions — boost from near-invisible grey */
    [data-testid="stCaptionContainer"] p,
    .stCaption p, small { color: var(--text-secondary) !important; }

    /* Metric widget */
    [data-testid="stMetric"] label { color: var(--text-secondary) !important; }
    [data-testid="stMetricValue"]   { color: var(--text-primary)   !important; }
    [data-testid="stMetricDelta"]   { font-size: 0.82rem !important; }

    /* ── Sidebar ────────────────────────────────────────────────── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d1117 0%, #0f1923 100%) !important;
        border-right: 1px solid var(--border-subtle) !important;
    }
    /* All sidebar text defaults to readable light */
    [data-testid="stSidebar"] *                { color: var(--text-secondary) !important; }
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] h4,
    [data-testid="stSidebar"] strong           { color: var(--text-primary) !important; }
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p { color: var(--text-secondary) !important; }

    /* Sidebar divider */
    [data-testid="stSidebar"] hr { border-color: var(--border-subtle) !important; }

    /* ── Sidebar logo block ─────────────────────────────────────── */
    .sidebar-brand {
        display: flex; align-items: center; gap: 10px;
        padding: 0.4rem 0 1.2rem 0;
        border-bottom: 1px solid var(--border-subtle);
        margin-bottom: 1.2rem;
    }
    .sidebar-brand .logo { font-size: 1.6rem; }
    .sidebar-brand .brand-text { line-height: 1.2; }
    .sidebar-brand .brand-name { font-size: 1.05rem; font-weight: 700; color: var(--accent) !important; letter-spacing: 0.02em; }
    .sidebar-brand .brand-sub  { font-size: 0.7rem; color: var(--text-muted) !important; letter-spacing: 0.06em; text-transform: uppercase; }

    /* ── All form inputs ────────────────────────────────────────── */
    /* Text input */
    [data-testid="stTextInput"] input {
        background: var(--bg-raised) !important;
        border: 1px solid var(--border) !important;
        color: var(--text-primary) !important;
        border-radius: 8px !important;
        font-size: 0.9rem !important;
    }
    [data-testid="stTextInput"] input::placeholder { color: var(--text-muted) !important; opacity: 1 !important; }
    [data-testid="stTextInput"] input:focus        { border-color: var(--border-focus) !important; box-shadow: 0 0 0 2px rgba(88,166,255,0.18) !important; }

    /* Number input — field + stepper buttons */
    [data-testid="stNumberInput"] input {
        background: var(--bg-raised) !important;
        border: 1px solid var(--border) !important;
        color: var(--text-primary) !important;
        border-radius: 8px !important;
        font-size: 0.9rem !important;
    }
    [data-testid="stNumberInput"] input:focus { border-color: var(--border-focus) !important; box-shadow: 0 0 0 2px rgba(88,166,255,0.18) !important; }
    /* Stepper +/- buttons */
    [data-testid="stNumberInput"] button {
        background: var(--bg-overlay) !important;
        border: 1px solid var(--border) !important;
        color: var(--text-primary) !important;
        border-radius: 6px !important;
    }
    [data-testid="stNumberInput"] button:hover { background: #2d333b !important; border-color: var(--accent) !important; }
    [data-testid="stNumberInput"] button svg   { fill: var(--text-primary) !important; stroke: var(--text-primary) !important; }

    /* Select box — the box itself */
    [data-testid="stSelectbox"] [data-baseweb="select"] > div {
        background: var(--bg-raised) !important;
        border: 1px solid var(--border) !important;
        border-radius: 8px !important;
        color: var(--text-primary) !important;
    }
    [data-testid="stSelectbox"] [data-baseweb="select"] > div:focus-within { border-color: var(--border-focus) !important; box-shadow: 0 0 0 2px rgba(88,166,255,0.18) !important; }
    /* Selected value text */
    [data-testid="stSelectbox"] [data-baseweb="select"] span { color: var(--text-primary) !important; }
    /* Dropdown arrow icon */
    [data-testid="stSelectbox"] svg { fill: var(--text-secondary) !important; }

    /* Selectbox dropdown popover */
    [data-baseweb="popover"] [data-baseweb="menu"] {
        background: var(--bg-overlay) !important;
        border: 1px solid var(--border) !important;
        border-radius: 8px !important;
        box-shadow: 0 8px 24px rgba(0,0,0,0.5) !important;
    }
    [data-baseweb="popover"] [role="option"] {
        background: var(--bg-overlay) !important;
        color: var(--text-primary) !important;
        font-size: 0.88rem !important;
        padding: 0.5rem 0.9rem !important;
    }
    [data-baseweb="popover"] [role="option"]:hover,
    [data-baseweb="popover"] [aria-selected="true"] {
        background: rgba(88,166,255,0.12) !important;
        color: var(--accent) !important;
    }

    /* Select slider */
    [data-testid="stSlider"] [data-baseweb="slider"] [data-testid="stTickBar"] {
        color: var(--text-secondary) !important;
    }
    [data-testid="stSlider"] [data-baseweb="slider"] > div > div { background: var(--border) !important; }
    [data-testid="stSlider"] [data-baseweb="slider"] [role="slider"] { background: var(--accent) !important; border-color: var(--accent) !important; box-shadow: 0 0 0 3px rgba(88,166,255,0.25) !important; }
    [data-testid="stSlider"] [data-baseweb="slider"] [data-testid="stSliderThumb"] { color: var(--text-primary) !important; background: var(--accent) !important; }
    /* Slider tick labels */
    [data-testid="stSlider"] p { color: var(--text-secondary) !important; font-size: 0.78rem !important; }
    /* Slider value tooltip (the floating label above thumb) */
    [data-testid="stSlider"] [data-baseweb="tooltip"] div { background: var(--bg-overlay) !important; color: var(--text-primary) !important; border: 1px solid var(--border) !important; border-radius: 6px !important; font-size: 0.8rem !important; padding: 2px 8px !important; }

    /* Expander */
    [data-testid="stExpander"] details { background: var(--bg-raised) !important; border: 1px solid var(--border-subtle) !important; border-radius: 8px !important; }
    [data-testid="stExpander"] summary { color: var(--text-secondary) !important; font-size: 0.85rem !important; }
    [data-testid="stExpander"] summary:hover { color: var(--text-primary) !important; }

    /* Tooltips (Streamlit help tooltip) */
    [data-testid="tooltipContent"],
    [data-testid="stTooltipContent"] {
        background: var(--bg-overlay) !important;
        color: var(--text-primary) !important;
        border: 1px solid var(--border) !important;
        border-radius: 6px !important;
        font-size: 0.82rem !important;
        padding: 6px 10px !important;
        box-shadow: 0 4px 16px rgba(0,0,0,0.5) !important;
    }

    /* Alert boxes — success / warning / info / error */
    [data-testid="stAlert"] {
        border-radius: 8px !important;
        font-size: 0.88rem !important;
    }
    /* Success */
    [data-testid="stAlert"][data-baseweb="notification"][kind="positive"],
    .stSuccess { background: rgba(63,185,80,0.12) !important; border-left: 4px solid var(--green) !important; color: #7ee787 !important; }
    /* Warning */
    .stWarning { background: rgba(227,179,65,0.12) !important; border-left: 4px solid var(--yellow) !important; color: #e3b341 !important; }
    /* Info */
    .stInfo    { background: rgba(88,166,255,0.12) !important; border-left: 4px solid var(--accent) !important; color: #79c0ff !important; }
    /* Error */
    .stError   { background: rgba(248,81,73,0.12) !important; border-left: 4px solid var(--red) !important; color: #ffa198 !important; }

    /* Spinner */
    .stSpinner > div { border-top-color: var(--accent) !important; }

    /* ── Buttons ────────────────────────────────────────────────── */
    button[kind="primary"], [data-testid="stButton"] button[kind="primary"] {
        background: linear-gradient(135deg, #1f6feb, #388bfd) !important;
        border: none !important; border-radius: 8px !important;
        color: #ffffff !important; font-weight: 600 !important;
        letter-spacing: 0.02em !important;
        transition: all 0.15s ease !important;
    }
    button[kind="primary"]:hover, [data-testid="stButton"] button[kind="primary"]:hover {
        background: linear-gradient(135deg, #388bfd, #58a6ff) !important;
        box-shadow: 0 4px 14px rgba(88,166,255,0.3) !important;
        transform: translateY(-1px) !important;
    }
    button[kind="secondary"], [data-testid="stButton"] button[kind="secondary"] {
        background: var(--bg-raised) !important;
        border: 1px solid var(--border) !important;
        border-radius: 8px !important;
        color: var(--text-primary) !important;
        font-weight: 500 !important;
    }
    button[kind="secondary"]:hover, [data-testid="stButton"] button[kind="secondary"]:hover {
        background: var(--bg-overlay) !important;
        border-color: var(--accent) !important;
        color: var(--accent) !important;
    }

    /* Chat input */
    [data-testid="stChatInput"] textarea {
        background: var(--bg-raised) !important;
        border: 1px solid var(--border) !important;
        color: var(--text-primary) !important;
        border-radius: 10px !important;
    }
    [data-testid="stChatInput"] textarea::placeholder { color: var(--text-muted) !important; }
    [data-testid="stChatInput"] textarea:focus        { border-color: var(--border-focus) !important; }
    [data-testid="stChatInput"] button { background: var(--accent) !important; border-radius: 8px !important; }

    /* Chat messages */
    [data-testid="stChatMessage"] { background: transparent !important; border: none !important; }

    /* Progress bar */
    [data-testid="stProgress"] > div > div { background: var(--accent) !important; }

    /* Divider */
    hr { border-color: var(--border-subtle) !important; }

    /* Tab strip */
    [data-testid="stTabs"] [data-baseweb="tab-list"] {
        gap: 4px; border-bottom: 1px solid var(--border-subtle) !important;
        background: transparent !important;
    }
    [data-testid="stTabs"] [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0 !important;
        font-weight: 500 !important; font-size: 0.88rem !important;
        padding: 0.5rem 1.1rem !important;
        color: var(--text-secondary) !important;
        background: transparent !important;
    }
    [data-testid="stTabs"] [data-baseweb="tab"][aria-selected="true"] {
        color: var(--text-primary) !important;
        border-bottom: 2px solid var(--accent) !important;
    }

    /* ── Agent badge ────────────────────────────────────────────── */
    .agent-badge {
        display: inline-flex; align-items: center; gap: 5px;
        padding: 3px 10px; border-radius: 20px;
        font-size: 0.72rem; font-weight: 600;
        margin: 2px 3px; letter-spacing: 0.03em;
    }
    .badge-education { background: #1f3a5f; color: #79c0ff; border: 1px solid #1f6feb; }
    .badge-portfolio { background: #1a3327; color: #56d364; border: 1px solid #238636; }
    .badge-market    { background: #3d2b1f; color: #f0a04b; border: 1px solid #bd561d; }
    .badge-planning  { background: #2d1f40; color: #d2a8ff; border: 1px solid #8957e5; }
    .badge-news      { background: #3b2a0a; color: #e3b341; border: 1px solid #9e6a03; }
    .badge-tax       { background: #1a3330; color: #39d353; border: 1px solid #196c2e; }

    /* Response meta row */
    .response-meta { display: flex; align-items: center; gap: 8px; margin-bottom: 6px; flex-wrap: wrap; }
    .meta-time { font-size: 0.7rem; color: var(--text-muted); font-family: 'JetBrains Mono', monospace; }

    /* ── Hero header ────────────────────────────────────────────── */
    .hero {
        background: linear-gradient(135deg, #0d1117 0%, #0f1f3d 50%, #0a0f1e 100%);
        border: 1px solid #1e2d3d; border-radius: 14px;
        padding: 1.6rem 2rem; margin-bottom: 1.4rem;
        position: relative; overflow: hidden;
    }
    .hero::before {
        content: ''; position: absolute; top: -50%; right: -10%;
        width: 400px; height: 400px;
        background: radial-gradient(circle, rgba(88,166,255,0.07) 0%, transparent 70%);
        pointer-events: none;
    }
    .hero-title { font-size: 1.75rem; font-weight: 700; color: var(--text-primary); margin: 0 0 0.25rem 0; letter-spacing: -0.02em; }
    .hero-title span { color: var(--accent); }
    .hero-sub   { font-size: 0.9rem; color: var(--text-secondary); margin: 0; font-weight: 400; }
    .hero-pills { display: flex; gap: 8px; margin-top: 1rem; flex-wrap: wrap; }
    .hero-pill  { background: rgba(88,166,255,0.09); border: 1px solid rgba(88,166,255,0.25); color: #79c0ff; padding: 3px 12px; border-radius: 20px; font-size: 0.72rem; font-weight: 500; letter-spacing: 0.02em; }

    /* Suggestion label */
    .suggest-label { font-size: 0.78rem; font-weight: 600; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.07em; margin-bottom: 0.5rem; }

    /* ── Glass card ─────────────────────────────────────────────── */
    .glass-card { background: var(--bg-raised); border: 1px solid var(--border-subtle); border-radius: 12px; padding: 1.2rem 1.4rem; margin-bottom: 1rem; }
    .glass-card h4 { font-size: 0.78rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.09em; color: var(--text-muted); margin: 0 0 0.9rem 0; }

    /* ── Custom metric card ─────────────────────────────────────── */
    .fin-metric { background: var(--bg-raised); border: 1px solid var(--border-subtle); border-radius: 10px; padding: 0.9rem 1rem; text-align: center; }
    .fin-metric .label { font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.09em; color: var(--text-muted); margin-bottom: 4px; }
    .fin-metric .value { font-size: 1.3rem; font-weight: 700; color: var(--text-primary); font-family: 'JetBrains Mono', monospace; }
    .fin-metric .delta-up   { font-size: 0.78rem; color: var(--green); margin-top: 2px; }
    .fin-metric .delta-down { font-size: 0.78rem; color: var(--red);   margin-top: 2px; }

    /* ── Section heading ────────────────────────────────────────── */
    .section-heading { font-size: 1.1rem; font-weight: 700; color: var(--text-primary); margin: 1.4rem 0 0.6rem 0; padding-bottom: 0.4rem; border-bottom: 1px solid var(--border-subtle); letter-spacing: -0.01em; }

    /* ── Disclaimer ─────────────────────────────────────────────── */
    .disclaimer { background: rgba(158,106,3,0.15); border-left: 3px solid var(--yellow); border-radius: 0 6px 6px 0; padding: 0.5rem 0.9rem; font-size: 0.78rem; color: #e3b341; margin-top: 0.8rem; }

    /* ── News item ──────────────────────────────────────────────── */
    .news-item { padding: 0.65rem 0; border-bottom: 1px solid var(--border-subtle); line-height: 1.45; }
    .news-item:last-child { border-bottom: none; }
    .news-title { color: var(--accent); font-size: 0.88rem; font-weight: 500; }
    .news-title:hover { color: #79c0ff; text-decoration: underline; }
    .news-meta  { color: var(--text-muted); font-size: 0.73rem; margin-top: 2px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
AGENT_META = {
    "education": ("📚", "Education",  "badge-education"),
    "portfolio": ("📊", "Portfolio",  "badge-portfolio"),
    "market":    ("📈", "Market",     "badge-market"),
    "planning":  ("🎯", "Planning",   "badge-planning"),
    "news":      ("📰", "News",       "badge-news"),
    "tax":       ("🏛️", "Tax",        "badge-tax"),
}

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(13,17,23,0.8)",
    font=dict(family="Inter", color="#c9d1d9", size=12),
    margin=dict(t=44, b=36, l=50, r=20),
    xaxis=dict(gridcolor="#21262d", linecolor="#30363d", zerolinecolor="#30363d"),
    yaxis=dict(gridcolor="#21262d", linecolor="#30363d", zerolinecolor="#30363d"),
    legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="rgba(0,0,0,0)"),
)


# ─────────────────────────────────────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────────────────────────────────────
def _init() -> None:
    defaults: dict = {
        "messages": [],
        "chat_display": [],   # list of {"role", "content", "agents", "elapsed"}
        "user_preferences": {},
        "portfolio_context": [],
        "resolved_tickers": [],
        "active_agents": [],
        "agent_responses": {},
        "rag_context": "",
        "final_response": "",
        "input_valid": True,
        "guardrail_error": "",
        "current_input": "",
        # RAG source attribution
        "rag_sources": [],
        # Market tab persistence
        "mkt_data": None,        # last fetched stock data dict
        "mkt_ticker": "",        # resolved ticker of last lookup
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init()


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def _agent_badges_html(agents: list[str]) -> str:
    parts = []
    for a in agents:
        icon, label, cls = AGENT_META.get(a, ("🤖", a.title(), "badge-education"))
        parts.append(f'<span class="agent-badge {cls}">{icon} {label}</span>')
    return "".join(parts)


def _run_graph(user_input: str) -> tuple[str, list[str], float]:
    """Invoke the LangGraph workflow. Returns (response, active_agents, elapsed_s)."""
    graph = get_graph()
    state: FinanceState = {
        "messages": st.session_state.messages + [HumanMessage(content=user_input)],
        "user_preferences": st.session_state.user_preferences,
        "portfolio_context": st.session_state.portfolio_context,
        "resolved_tickers": [],
        "active_agents": [],
        "agent_responses": {},
        "rag_context": "",
        "rag_sources": [],
        "final_response": "",
        "input_valid": True,
        "guardrail_error": "",
        "current_input": user_input,
    }
    t0 = time.time()
    result = graph.invoke(state)
    elapsed = time.time() - t0

    st.session_state.messages = result.get("messages", state["messages"])
    st.session_state.active_agents = result.get("active_agents", [])
    st.session_state.resolved_tickers = result.get("resolved_tickers", [])
    st.session_state.agent_responses = result.get("agent_responses", {})
    st.session_state.rag_context = result.get("rag_context", "")

    return (
        result.get("final_response", "I couldn't generate a response. Please try again."),
        result.get("active_agents", []),
        elapsed,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
def _render_sidebar() -> None:
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <span class="logo">💹</span>
                <div class="brand-text">
                    <div class="brand-name">FinanceAI</div>
                    <div class="brand-sub">Multi-Agent Assistant</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### Your Profile")

        risk = st.selectbox(
            "Risk Tolerance",
            ["conservative", "moderate", "aggressive"],
            index=1,
            key="sb_risk",
        )
        horizon = st.selectbox(
            "Investment Horizon",
            ["short (< 3 years)", "medium (3–10 years)", "long (> 10 years)"],
            index=2,
            key="sb_horizon",
        )
        age = st.number_input("Age", min_value=18, max_value=100, value=30, key="sb_age")

        col_a, col_b = st.columns(2)
        with col_a:
            monthly_savings = st.number_input("Monthly Savings ($)", min_value=0, value=500, step=50, key="sb_monthly")
        with col_b:
            current_savings = st.number_input("Current Savings ($)", min_value=0, value=0, step=1000, key="sb_current")

        target = st.number_input("Financial Target ($)", min_value=0, value=0, step=10000, key="sb_target")

        st.session_state.user_preferences = {
            "risk_tolerance": risk.split(" ")[0],
            "investment_horizon": horizon.split(" ")[0],
            "age": age,
            "monthly_savings": float(monthly_savings),
            "target_amount": float(target),
            "current_savings": float(current_savings),
        }

        st.divider()

        # Active agents for last query
        if st.session_state.active_agents:
            st.markdown("**Last query routed to:**")
            badges = _agent_badges_html(st.session_state.active_agents)
            st.markdown(f'<div style="margin-top:4px">{badges}</div>', unsafe_allow_html=True)
            st.markdown("")

        # Agent directory
        with st.expander("Agent Directory", expanded=False):
            for key, (icon, label, cls) in AGENT_META.items():
                st.markdown(
                    f'<span class="agent-badge {cls}">{icon} {label}</span>',
                    unsafe_allow_html=True,
                )

        st.divider()
        st.markdown(
            '<div class="disclaimer">Educational purposes only. Not financial advice.</div>',
            unsafe_allow_html=True,
        )

        st.markdown("")
        if st.button("Clear Chat", use_container_width=True, key="clear_chat"):
            st.session_state.messages = []
            st.session_state.chat_display = []
            st.session_state.active_agents = []
            st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# Tab 1 — Chat
# ─────────────────────────────────────────────────────────────────────────────
def render_chat_tab() -> None:
    st.markdown(
        """
        <div class="hero">
            <p class="hero-title">💹 <span>Finance</span>AI Assistant</p>
            <p class="hero-sub">Ask about stocks, portfolios, markets, retirement, taxes, and more.
            Powered by Claude Sonnet + multi-agent reasoning.</p>
            <div class="hero-pills">
                <span class="hero-pill">📚 Financial Education</span>
                <span class="hero-pill">📈 Live Market Data</span>
                <span class="hero-pill">📊 Portfolio Analysis</span>
                <span class="hero-pill">🎯 Goal Planning</span>
                <span class="hero-pill">🏛️ Tax Guidance</span>
                <span class="hero-pill">📰 Market News</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Suggestion buttons — only shown when chat is empty
    if not st.session_state.chat_display:
        st.markdown('<div class="suggest-label">Try asking</div>', unsafe_allow_html=True)
        suggestions = [
            ("📚 What is a P/E ratio?",     "What is a P/E ratio and how does it help evaluate whether a stock is cheap or expensive?"),
            ("📈 Analyze Apple stock",       "Analyze Apple stock — current price, fundamentals, and outlook"),
            ("🎯 Retire at 60",              "How much should I save monthly to retire comfortably at 60?"),
            ("📊 Review my portfolio",       "Review this portfolio: 50% AAPL, 30% MSFT, 20% GOOGL"),
            ("🏛️ Roth IRA vs 401(k)",        "What is the difference between a Roth IRA and a 401(k)?"),
            ("📰 Market news today",         "What is happening in the stock market today?"),
        ]
        cols = st.columns(3)
        for i, (label, query) in enumerate(suggestions):
            with cols[i % 3]:
                if st.button(label, use_container_width=True, key=f"sugg_{i}"):
                    st.session_state["_pending"] = query

    # Render chat history
    for item in st.session_state.chat_display:
        role = item["role"]
        content = item["content"]
        agents = item.get("agents", [])
        elapsed = item.get("elapsed", 0.0)

        with st.chat_message(role, avatar="👤" if role == "user" else "💹"):
            if role == "assistant" and agents:
                badges = _agent_badges_html(agents)
                st.markdown(
                    f'<div class="response-meta">'
                    f'{badges}'
                    f'<span class="meta-time">{elapsed:.1f}s</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            st.markdown(content)

    # Handle suggestion button click
    if "_pending" in st.session_state:
        pending = st.session_state.pop("_pending")
        _handle_chat(pending)
        st.rerun()

    # Chat input
    user_query = st.chat_input(
        "Ask about any stock (ticker or company name), portfolio, tax, or financial concept...",
        max_chars=settings.max_input_length,
    )
    if user_query:
        _handle_chat(user_query)
        st.rerun()


def _handle_chat(user_input: str) -> None:
    st.session_state.chat_display.append({"role": "user", "content": user_input, "agents": [], "elapsed": 0.0})
    with st.spinner("Routing to agents…"):
        try:
            response, agents, elapsed = _run_graph(user_input)
        except Exception as exc:
            logger.error("Graph invocation failed for input '%s': %s", user_input[:80], exc, exc_info=True)
            response = f"❌ **Error:** {exc}\n\nPlease check your API keys and try again."
            agents, elapsed = [], 0.0
    st.session_state.chat_display.append({
        "role": "assistant",
        "content": response,
        "agents": agents,
        "elapsed": elapsed,
    })
    # Trim
    if len(st.session_state.chat_display) > 100:
        st.session_state.chat_display = st.session_state.chat_display[-100:]
        st.session_state.messages = st.session_state.messages[-50:]


# ─────────────────────────────────────────────────────────────────────────────
# Tab 2 — Portfolio Analysis
# ─────────────────────────────────────────────────────────────────────────────
def render_portfolio_tab() -> None:
    st.markdown('<p class="section-heading">Portfolio Analysis</p>', unsafe_allow_html=True)
    st.caption("Enter your holdings — ticker symbol or company name — with percentage allocations.")

    col_input, col_viz = st.columns([1, 1], gap="large")

    with col_input:
        st.markdown('<div class="glass-card"><h4>Holdings</h4>', unsafe_allow_html=True)

        if "portfolio_holdings" not in st.session_state:
            st.session_state.portfolio_holdings = [
                {"ticker": "VOO",  "allocation": 40.0},
                {"ticker": "QQQ",  "allocation": 20.0},
                {"ticker": "BND",  "allocation": 20.0},
                {"ticker": "VEA",  "allocation": 10.0},
                {"ticker": "VWO",  "allocation": 10.0},
            ]

        n = int(st.number_input("Number of holdings", min_value=1, max_value=20,
                                value=len(st.session_state.portfolio_holdings)))
        holdings = []
        total_alloc = 0.0
        for i in range(n):
            c1, c2 = st.columns([3, 2])
            with c1:
                default_ticker = st.session_state.portfolio_holdings[i]["ticker"] if i < len(st.session_state.portfolio_holdings) else ""
                ticker = st.text_input(f"Ticker / Company {i+1}", value=default_ticker,
                                       key=f"p_t_{i}", placeholder="AAPL or Apple").upper()
            with c2:
                default_alloc = st.session_state.portfolio_holdings[i]["allocation"] if i < len(st.session_state.portfolio_holdings) else 0.0
                alloc = st.number_input(f"Weight % {i+1}", min_value=0.0, max_value=100.0,
                                        value=default_alloc, step=1.0, key=f"p_a_{i}")
            if ticker:
                holdings.append({"ticker": ticker, "allocation": alloc})
                total_alloc += alloc

        if holdings:
            diff = abs(total_alloc - 100)
            if diff > 0.5:
                st.warning(f"Total: {total_alloc:.1f}% — must equal 100%")
            else:
                st.success(f"✓ Allocation: {total_alloc:.1f}%")

        st.markdown('</div>', unsafe_allow_html=True)
        analyze_btn = st.button("Analyze Portfolio", type="primary", use_container_width=True)

    with col_viz:
        if holdings:
            labels = [h["ticker"] for h in holdings if h["allocation"] > 0]
            values = [h["allocation"] for h in holdings if h["allocation"] > 0]
            if labels:
                # Donut chart
                fig_donut = go.Figure(go.Pie(
                    labels=labels, values=values, hole=0.55,
                    textinfo="label+percent", textfont_size=11,
                    marker=dict(
                        colors=px.colors.qualitative.Bold,
                        line=dict(color="#0d1117", width=2),
                    ),
                ))
                fig_donut.update_layout(
                    title=dict(text="Allocation", font=dict(size=13, color="#8b949e"), x=0.5),
                    showlegend=False, height=300,
                    **{k: v for k, v in PLOTLY_LAYOUT.items() if k != "xaxis" and k != "yaxis"},
                )
                fig_donut.add_annotation(
                    text=f"<b>{len(labels)}</b><br><span style='font-size:10px'>holdings</span>",
                    x=0.5, y=0.5, showarrow=False, font=dict(size=16, color="#e6edf3"),
                    align="center",
                )
                st.plotly_chart(fig_donut, width="stretch")

                # Horizontal bar
                fig_bar = go.Figure(go.Bar(
                    x=values, y=labels, orientation="h",
                    marker=dict(color=values, colorscale="Blues", line=dict(color="rgba(0,0,0,0)")),
                    text=[f"{v:.1f}%" for v in values], textposition="auto",
                ))
                fig_bar.update_layout(
                    title=dict(text="Weight Breakdown", font=dict(size=13, color="#8b949e")),
                    height=max(180, len(labels) * 32 + 60),
                    **PLOTLY_LAYOUT,
                )
                fig_bar.update_yaxes(autorange="reversed")
                st.plotly_chart(fig_bar, width="stretch")

    # AI analysis
    if analyze_btn and holdings:
        st.session_state.portfolio_context = holdings
        q = ("Analyze this portfolio: "
             + ", ".join(f"{h['ticker']} ({h['allocation']}%)" for h in holdings)
             + f". My risk tolerance is {st.session_state.user_preferences.get('risk_tolerance', 'moderate')}.")
        st.markdown('<p class="section-heading">AI Analysis</p>', unsafe_allow_html=True)
        with st.spinner("Analyzing…"):
            try:
                resp, agents, elapsed = _run_graph(q)
            except Exception as exc:
                logger.error("Portfolio analysis failed: %s", exc, exc_info=True)
                resp, agents, elapsed = f"Error: {exc}", [], 0.0
        if agents:
            st.markdown(_agent_badges_html(agents), unsafe_allow_html=True)
        st.markdown(resp)


# ─────────────────────────────────────────────────────────────────────────────
# Tab 3 — Market Overview
# ─────────────────────────────────────────────────────────────────────────────
def render_market_tab() -> None:
    import yfinance as yf
    from src.tools.market_data import get_stock_data

    st.markdown('<p class="section-heading">Market Overview</p>', unsafe_allow_html=True)
    st.caption("Look up any stock by ticker symbol OR company name — both work.")

    c1, c2, c3 = st.columns([4, 1, 1])
    with c1:
        query = st.text_input(
            "", placeholder="e.g.  AAPL  ·  Apple  ·  TSLA  ·  Tesla  ·  Microsoft",
            key="mkt_q", label_visibility="collapsed",
        )
    with c2:
        period = st.selectbox(
            "", ["1mo", "3mo", "6mo", "1y", "2y"],
            key="mkt_period", label_visibility="collapsed",
        )
    with c3:
        lookup_btn = st.button("Look Up", type="primary", use_container_width=True)

    # ── Fetch new data when button is clicked ──────────────────────────────
    if lookup_btn and query:
        with st.spinner(f"Fetching '{query}'…"):
            fetched = get_stock_data(query)
        if fetched.get("error"):
            st.error(f"Could not find data for **{query}**.")
            st.info("Try: AAPL, MSFT, Google, Amazon, Tesla, SPY, VOO, NVDA")
            st.session_state.mkt_data = None
            st.session_state.mkt_ticker = ""
        else:
            st.session_state.mkt_data = fetched
            st.session_state.mkt_ticker = fetched.get("ticker", "")

    # ── If no data in session state yet, show the empty prompt ────────────
    data = st.session_state.get("mkt_data")
    if not data:
        st.markdown(
            """
            <div style="text-align:center; padding:3rem 0; color:var(--text-muted);">
                <div style="font-size:3rem">📈</div>
                <p>Enter a ticker symbol or company name above and click <strong>Look Up</strong></p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # ── Render with persisted data ─────────────────────────────────────────
    ticker   = data.get("ticker", "N/A")
    name     = data.get("company_name", ticker)
    sector   = data.get("sector", "N/A")
    industry = data.get("industry", "N/A")

    # Stock header
    st.markdown(
        f"""
        <div style="margin-bottom:1rem;">
            <span style="font-size:1.5rem; font-weight:700; color:var(--text-primary);">{name}</span>
            <span style="font-size:1rem; color:var(--text-muted); margin-left:8px;">({ticker})</span><br>
            <span style="font-size:0.78rem; color:var(--text-muted);">{sector} · {industry}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Metric cards
    current_price = data.get("current_price")
    change_pct    = data.get("price_change_pct_1d")
    market_cap    = data.get("market_cap")
    pe            = data.get("pe_ratio")
    beta          = data.get("beta")
    div_yield     = data.get("dividend_yield")
    high_52       = data.get("week_52_high")
    low_52        = data.get("week_52_low")

    def _metric(label: str, value: str, delta_html: str = "") -> str:
        return (
            f'<div class="fin-metric">'
            f'<div class="label">{label}</div>'
            f'<div class="value">{value}</div>'
            f'{delta_html}'
            f'</div>'
        )

    price_str  = f"${current_price:,.2f}" if current_price else "—"
    delta_html = ""
    if change_pct is not None:
        cls   = "delta-up" if change_pct >= 0 else "delta-down"
        arrow = "▲" if change_pct >= 0 else "▼"
        delta_html = f'<div class="{cls}">{arrow} {abs(change_pct):.2f}%</div>'

    mc_str = f"${market_cap/1e9:.1f}B" if market_cap else "—"
    pe_str  = f"{pe:.1f}x" if pe else "—"
    b_str   = f"{beta:.2f}" if beta else "—"
    dy_str  = f"{div_yield*100:.2f}%" if div_yield else "—"

    cols = st.columns(5)
    for col, (label, val, dh) in zip(cols, [
        ("Price",      price_str, delta_html),
        ("Market Cap", mc_str,    ""),
        ("P/E Ratio",  pe_str,    ""),
        ("Beta",       b_str,     ""),
        ("Div. Yield", dy_str,    ""),
    ]):
        col.markdown(f'<div style="padding:2px">{_metric(label, val, dh)}</div>', unsafe_allow_html=True)

    # 52-week range bar
    if high_52 and low_52 and current_price:
        pct = max(0.0, min(1.0, (current_price - low_52) / (high_52 - low_52) if high_52 != low_52 else 0.5))
        st.markdown(
            f"""
            <div style="margin:1rem 0 0.4rem;font-size:0.75rem;color:var(--text-muted);
                        text-transform:uppercase;letter-spacing:0.06em;">52-Week Range</div>
            <div style="display:flex;align-items:center;gap:10px;margin-bottom:1rem;">
                <span style="font-size:0.8rem;color:var(--text-muted);
                             font-family:'JetBrains Mono',monospace">${low_52:,.0f}</span>
                <div style="flex:1;height:6px;background:var(--border-subtle);
                            border-radius:3px;position:relative;">
                    <div style="position:absolute;left:0;top:0;height:100%;
                                width:{pct*100:.1f}%;
                                background:linear-gradient(90deg,#238636,#3fb950);
                                border-radius:3px;"></div>
                    <div style="position:absolute;top:-4px;
                                left:calc({pct*100:.1f}% - 7px);
                                width:14px;height:14px;background:var(--text-primary);
                                border-radius:50%;border:2px solid var(--bg-page);"></div>
                </div>
                <span style="font-size:0.8rem;color:var(--text-muted);
                             font-family:'JetBrains Mono',monospace">${high_52:,.0f}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Price chart — always re-rendered with the current `period` selector value
    # so changing the period dropdown instantly updates the chart without re-fetching fundamentals.
    try:
        hist = yf.Ticker(ticker).history(period=period)
        if not hist.empty:
            fig = go.Figure()
            fig.add_trace(go.Candlestick(
                x=hist.index,
                open=hist["Open"], high=hist["High"],
                low=hist["Low"],   close=hist["Close"],
                name=ticker,
                increasing=dict(line=dict(color="#3fb950"), fillcolor="#196c2e"),
                decreasing=dict(line=dict(color="#f85149"), fillcolor="#67060c"),
            ))
            fig.add_trace(go.Bar(
                x=hist.index, y=hist["Volume"],
                name="Volume", yaxis="y2",
                marker_color="rgba(88,166,255,0.15)",
            ))
            fig.update_layout(
                **PLOTLY_LAYOUT,
                title=dict(text=f"{name} · {period}", font=dict(size=13, color="#8b949e")),
                yaxis_title="Price (USD)",
                yaxis2=dict(overlaying="y", side="right", showgrid=False,
                            title="Volume", title_font_color="#8b949e"),
                height=420,
                xaxis_rangeslider_visible=False,
            )
            st.plotly_chart(fig, width="stretch")
        else:
            st.info(f"No historical data available for {ticker} over {period}.")
    except Exception as e:
        st.warning(f"Chart unavailable: {e}")

    # News
    if data.get("news"):
        st.markdown('<p class="section-heading">Recent News</p>', unsafe_allow_html=True)
        for item in data["news"][:5]:
            title = item.get("title", "")
            link  = item.get("link", "")
            pub   = item.get("publisher", "")
            if title:
                href = f'href="{link}" target="_blank"' if link else ""
                st.markdown(
                    f'<div class="news-item">'
                    f'<a class="news-title" {href}>{title}</a>'
                    f'<div class="news-meta">{pub}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    # AI analysis — only run once per ticker lookup (cached in session state)
    analysis_key = f"mkt_analysis_{ticker}"
    st.markdown('<p class="section-heading">AI Analysis</p>', unsafe_allow_html=True)

    if analysis_key not in st.session_state:
        with st.spinner("Generating analysis…"):
            try:
                analysis, agents, elapsed = _run_graph(f"Analyze {name} ({ticker}) stock in detail")
                st.session_state[analysis_key] = (analysis, agents, elapsed)
            except Exception as exc:
                logger.error("Market AI analysis failed for %s: %s", ticker, exc, exc_info=True)
                st.session_state[analysis_key] = (f"Error: {exc}", [], 0.0)

    analysis, agents, elapsed = st.session_state[analysis_key]
    if agents:
        badges = _agent_badges_html(agents)
        st.markdown(
            f'<div class="response-meta">{badges}<span class="meta-time">{elapsed:.1f}s</span></div>',
            unsafe_allow_html=True,
        )
    st.markdown(analysis)


# ─────────────────────────────────────────────────────────────────────────────
# Tab 4 — Goal Planner
# ─────────────────────────────────────────────────────────────────────────────
def render_goal_planner_tab() -> None:
    import math

    st.markdown('<p class="section-heading">Goal Planner</p>', unsafe_allow_html=True)
    st.caption("Define your financial goal and see a personalized savings projection.")

    col_form, col_chart = st.columns([1, 1], gap="large")

    with col_form:
        st.markdown('<div class="glass-card"><h4>Goal Settings</h4>', unsafe_allow_html=True)
        goal_type = st.selectbox("Goal Type", [
            "Retirement", "Emergency Fund", "Home Purchase",
            "College Fund", "Investment Portfolio", "Custom Goal",
        ])
        target_amount   = st.number_input("Target Amount ($)",      min_value=1000,  max_value=10_000_000, value=1_000_000, step=10_000)
        current_savings = st.number_input("Current Savings ($)",    min_value=0,     max_value=10_000_000,
                                          value=int(st.session_state.user_preferences.get("current_savings", 0)), step=1000)
        monthly_contrib = st.number_input("Monthly Contribution ($)", min_value=0,   max_value=100_000,
                                          value=int(st.session_state.user_preferences.get("monthly_savings", 500)), step=50)
        timeline_years  = st.slider("Time Horizon (years)", min_value=1, max_value=40, value=20)
        risk = st.select_slider("Risk Profile", options=["conservative", "moderate", "aggressive"],
                                value=st.session_state.user_preferences.get("risk_tolerance", "moderate"))
        st.markdown('</div>', unsafe_allow_html=True)

        st.session_state.user_preferences.update({
            "target_amount": float(target_amount),
            "current_savings": float(current_savings),
            "monthly_savings": float(monthly_contrib),
            "risk_tolerance": risk,
            "investment_horizon": "long" if timeline_years > 10 else ("medium" if timeline_years > 3 else "short"),
        })
        plan_btn = st.button("Generate AI Plan", type="primary", use_container_width=True)

    with col_chart:
        rate_map    = {"conservative": 0.05, "moderate": 0.07, "aggressive": 0.10}
        annual_rate = rate_map.get(risk, 0.07)
        monthly_rate = annual_rate / 12

        years = list(range(0, timeline_years + 1))
        portfolio_values, contributions_list = [], []
        for y in years:
            n = y * 12
            fv_annuity = monthly_contrib * ((1 + monthly_rate)**n - 1) / monthly_rate if monthly_rate else monthly_contrib * n
            fv_lump    = current_savings * (1 + annual_rate)**y
            portfolio_values.append(fv_annuity + fv_lump)
            contributions_list.append(current_savings + monthly_contrib * 12 * y)

        final_value        = portfolio_values[-1]
        total_contributed  = contributions_list[-1]
        investment_growth  = final_value - total_contributed

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=years, y=portfolio_values, name="Projected Value",
            fill="tozeroy", fillcolor="rgba(63,185,80,0.08)",
            line=dict(color="#3fb950", width=2.5),
            hovertemplate="Year %{x}: $%{y:,.0f}<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=years, y=contributions_list, name="Total Contributed",
            line=dict(color="#58a6ff", width=2, dash="dot"),
            hovertemplate="Year %{x}: $%{y:,.0f}<extra></extra>",
        ))
        if target_amount:
            fig.add_hline(
                y=target_amount, line_dash="dash", line_color="#e3b341",
                annotation_text=f"Target ${target_amount:,.0f}",
                annotation_font_color="#e3b341", annotation_position="top left",
            )
        fig.update_layout(
            title=dict(text=f"{goal_type} Projection · {risk.title()} (~{annual_rate*100:.0f}%/yr)",
                       font=dict(size=13, color="#8b949e")),
            xaxis_title="Years", yaxis_title="Value ($)",
            height=340, hovermode="x unified",
            **PLOTLY_LAYOUT,
        )
        # Override legend separately to avoid duplicate-key conflict with PLOTLY_LAYOUT
        fig.update_layout(legend=dict(orientation="h", y=1.08, x=0))
        fig.update_yaxes(tickprefix="$", tickformat=",.0f")
        st.plotly_chart(fig, width="stretch")

        # Summary metrics
        m1, m2, m3 = st.columns(3)
        for col, (label, val) in zip([m1, m2, m3], [
            ("Projected Value",    f"${final_value:,.0f}"),
            ("Total Contributed",  f"${total_contributed:,.0f}"),
            ("Investment Growth",  f"${investment_growth:,.0f}"),
        ]):
            col.markdown(
                f'<div class="fin-metric"><div class="label">{label}</div><div class="value" style="font-size:1.1rem">{val}</div></div>',
                unsafe_allow_html=True,
            )

        # Time-to-goal callout
        if target_amount:
            if final_value >= target_amount:
                for y, v in zip(years, portfolio_values):
                    if v >= target_amount:
                        st.markdown(
                            f'<div style="margin-top:0.8rem;background:rgba(63,185,80,0.1);border:1px solid #238636;'
                            f'border-radius:8px;padding:0.6rem 1rem;color:#3fb950;font-weight:600;">'
                            f'🎯 On track to hit your goal in <strong>{y} years</strong>!</div>',
                            unsafe_allow_html=True,
                        )
                        break
            else:
                shortfall = target_amount - final_value
                st.markdown(
                    f'<div style="margin-top:0.8rem;background:rgba(227,179,65,0.1);border:1px solid #9e6a03;'
                    f'border-radius:8px;padding:0.6rem 1rem;color:#e3b341;">'
                    f'⚠️ Projected shortfall: <strong>${shortfall:,.0f}</strong>. Consider increasing contributions or timeline.</div>',
                    unsafe_allow_html=True,
                )

    # AI guidance
    if plan_btn:
        q = (f"Help me plan for {goal_type.lower()}. Target ${target_amount:,.0f} in {timeline_years} years. "
             f"I have ${current_savings:,.0f} saved and can invest ${monthly_contrib}/month. Risk: {risk}.")
        st.markdown('<p class="section-heading">AI Planning Guidance</p>', unsafe_allow_html=True)
        with st.spinner("Generating your personalized plan…"):
            try:
                resp, agents, elapsed = _run_graph(q)
            except Exception as exc:
                logger.error("Goal planner failed for '%s': %s", goal_type, exc, exc_info=True)
                resp, agents, elapsed = f"Error: {exc}", [], 0.0
        if agents:
            st.markdown(
                f'<div class="response-meta">{_agent_badges_html(agents)}<span class="meta-time">{elapsed:.1f}s</span></div>',
                unsafe_allow_html=True,
            )
        st.markdown(resp)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    _render_sidebar()

    tab1, tab2, tab3, tab4 = st.tabs([
        "💬  Chat",
        "📊  Portfolio",
        "📈  Market",
        "🎯  Goal Planner",
    ])

    with tab1:
        render_chat_tab()
    with tab2:
        render_portfolio_tab()
    with tab3:
        render_market_tab()
    with tab4:
        render_goal_planner_tab()


if __name__ == "__main__":
    main()
