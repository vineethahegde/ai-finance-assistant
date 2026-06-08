# AI Finance Assistant

A production-ready multi-agent AI system for financial education, portfolio analysis, market intelligence, and financial planning. Built with **LangGraph**, **Claude Sonnet**, **ChromaDB RAG**, **yFinance**, and **Streamlit**.

---

## Table of Contents

1. [Features](#features)
2. [Architecture Overview](#architecture-overview)
3. [Setup Instructions](#setup-instructions)
4. [Configuration](#configuration)
5. [Usage Examples](#usage-examples)
6. [API Documentation](#api-documentation)
7. [Running Tests](#running-tests)
8. [Troubleshooting Guide](#troubleshooting-guide)
9. [Docker Deployment](#docker-deployment)
10. [Project Structure](#project-structure)

> **Deep-dive docs:** See [`docs/technical_design.md`](docs/technical_design.md) for architecture decisions, agent communication protocols, RAG implementation details, and performance analysis.

---

## Features

- **6 specialized AI agents** — education, portfolio analysis, market analysis, goal planning, news synthesis, tax education
- **Smart routing** — Claude-powered router automatically selects the right agent(s) per query
- **Parallel multi-agent execution** — complex questions invoke multiple agents simultaneously via LangGraph `Send()` API
- **Category-filtered RAG** — 50 curated financial documents indexed in ChromaDB; each agent queries only its domain category
- **Source attribution** — every RAG-powered response cites the knowledge-base documents used
- **Live market data** — yFinance supports both ticker symbols (`AAPL`) and company names (`Apple`)
- **Input guardrails** — length validation, content filtering, automatic ticker/company name resolution
- **LangSmith tracing** — every request traced for latency, token usage, and workflow visualization
- **Streamlit UI** — chatbox, portfolio analyzer, market overview, goal planner

---

## Architecture Overview

### System Diagram

```
User Input (Streamlit UI)
        │
        ▼
┌─────────────────────┐
│   Input Guardrails  │  ← length check, content filter, ticker resolution
└────────┬────────────┘
         │ valid            blocked
         ▼                    ▼
┌─────────────────────┐   ┌──────────────────┐
│   Router Agent      │   │  Blocked Node     │
│   (Claude Sonnet)   │   │  (error + disc.)  │
│  selects 1–3 agents │   └──────────────────┘
│  pre-fetches RAG    │
└────────┬────────────┘
         │  LangGraph Send() — parallel fan-out
    ┌────┴──────────────────────────────────┐
    ▼        ▼        ▼       ▼      ▼     ▼
 Education Portfolio Market Planning News  Tax
  Agent    Agent    Agent   Agent  Agent Agent
    │        │        │       │      │     │
    └────────┴────────┴───────┴──────┴─────┘
                       │
                       ▼
            ┌──────────────────────┐
            │  Response Synthesizer │
            │  merges outputs       │
            │  appends RAG sources  │
            │  appends disclaimer   │
            └──────────┬───────────┘
                       │
                       ▼
               Streamlit UI Response
```

### Core Components

| Component | Technology | Purpose |
|---|---|---|
| Agent Orchestration | LangGraph `StateGraph` | Workflow with guardrail → router → fan-out → synthesizer |
| Language Model | Claude Sonnet (`claude-sonnet-4-5`) | Powers all agents and the router |
| Vector Database | ChromaDB + `all-MiniLM-L6-v2` | RAG semantic search over 50 financial documents |
| Market Data | yFinance | Real-time quotes, fundamentals, news, history |
| State Management | `FinanceState` TypedDict | Preserves conversation history, user preferences, RAG context |
| Tracing | LangSmith | End-to-end workflow visibility |
| UI | Streamlit | 4-tab interactive web application |

### Agent Responsibilities

| Agent | Domain | Uses RAG | Data Sources |
|---|---|---|---|
| Education | Financial concepts, investing basics | ✅ (education category) | ChromaDB |
| Portfolio | Holdings analysis, diversification | ❌ | User-provided holdings |
| Market | Live prices, technicals, fundamentals | ❌ | yFinance API |
| Planning | Savings projections, retirement | ✅ (planning category) | ChromaDB + user preferences |
| News | Market news synthesis | ❌ | yFinance news |
| Tax | Capital gains, accounts, strategies | ✅ (tax category) | ChromaDB |

### RAG Pipeline

```
data/knowledge_base/*.md  (50 documents)
         │
         ▼ src/rag/ingest.py
  RecursiveCharacterTextSplitter (chunk=500, overlap=50)
         │
         ▼
  HuggingFace all-MiniLM-L6-v2 embeddings
         │
         ▼
  ChromaDB (cosine similarity, category metadata)
         │
         ▼  src/rag/retriever.py
  retrieve(query, category="tax")  ← category filter
         │
         ▼
  [Source 1: Capital Gains Taxes (relevance: 0.91)]
  ...context passed to agent LLM prompt...
```

---

## Setup Instructions

### Prerequisites

- Python 3.10+
- An [Anthropic API key](https://console.anthropic.com) (Claude Sonnet)
- Optional: A [LangSmith API key](https://smith.langchain.com) for tracing

### 1. Clone and Install

```bash
git clone <your-repo-url>
cd ai-finance-assistant
pip install -r requirements.txt
```

### 2. Configure Environment Variables

```bash
cp .env.example .env
```

Edit `.env`:

```env
# Required
ANTHROPIC_API_KEY=sk-ant-api03-...

# Optional — enables LangSmith tracing
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=lsv2_pt_...
LANGCHAIN_PROJECT=ai-finance-assistant

# App settings
APP_ENV=development
LOG_LEVEL=INFO
```

### 3. Build the RAG Knowledge Base

```bash
python -m src.rag.ingest
```

This downloads the embedding model (~90 MB, one-time) and indexes all 50 financial documents into ChromaDB. Takes ~60 seconds on first run.

To force a rebuild (e.g. after changing documents):

```bash
python -m src.rag.ingest --force
```

### 4. Launch the App

```bash
# Recommended — handles RAG init automatically
python run.py

# Or launch Streamlit directly
streamlit run src/web_app/app.py
```

Open [http://localhost:8501](http://localhost:8501)

> **Note:** Because `fileWatcherType = "none"` is set in `.streamlit/config.toml`, Streamlit will **not** hot-reload when you edit source files. Restart the app manually after code changes: press `Ctrl+C` then rerun.

---

## Configuration

All non-secret settings live in `config.yaml`. Secrets go in `.env`.

### `config.yaml` Reference

| Section | Key | Default | Description |
|---|---|---|---|
| `llm` | `model` | `claude-sonnet-4-5` | Anthropic model name |
| `llm` | `max_tokens` | `4096` | Max tokens per LLM response |
| `llm` | `temperature` | `0.3` | LLM creativity (0=deterministic) |
| `rag` | `chunk_size` | `500` | Characters per document chunk |
| `rag` | `chunk_overlap` | `50` | Overlap between adjacent chunks |
| `rag` | `top_k` | `5` | Number of RAG results returned |
| `rag` | `embedding_model` | `all-MiniLM-L6-v2` | Sentence transformer model |
| `market_data` | `cache_ttl_seconds` | `300` | Market data cache TTL (5 min) |
| `market_data` | `max_retries` | `3` | yFinance retry attempts |
| `guardrails` | `max_input_length` | `1000` | Max query characters |
| `guardrails` | `min_input_length` | `3` | Min query characters |
| `agents` | `router.max_agents_per_query` | `3` | Max parallel agents per turn |
| `workflow` | `timeout_seconds` | `60` | Graph execution timeout |

### Override Precedence (highest → lowest)

1. System environment variables (CI / Docker `-e` flags)
2. `.env` file
3. `config.yaml`
4. Hardcoded defaults in `src/core/config.py`

---

## Usage Examples

### Chat Tab — Single Agent

**Financial Education**
> "What is dollar-cost averaging and why does it reduce risk?"

The Education agent retrieves relevant knowledge-base documents (e.g. `07_compound_interest.md`, `11_dollar_cost_averaging.md`) and explains the concept with inline citations.

**Market Lookup**
> "What is the current price and outlook for NVDA?"

The Market agent fetches live data from yFinance — price, P/E ratio, 52-week range, beta — and provides an LLM analysis.

**Tax Education**
> "How does tax-loss harvesting work? When should I use it?"

The Tax agent retrieves `23_tax_loss_harvesting.md` and related documents, explains the strategy with examples.

---

### Chat Tab — Multi-Agent (Parallel)

These queries automatically invoke multiple agents simultaneously:

**Market + Planning**
> "I have $50,000 saved. Given the current market conditions, how should I invest for retirement in 20 years?"

→ Market agent analyzes current conditions; Planning agent calculates compound projections for conservative/moderate/aggressive profiles.

**Market + Portfolio**
> "Should I add NVIDIA to my portfolio? I currently hold AAPL 40%, MSFT 30%, BND 30%."

→ Market agent fetches NVDA data; Portfolio agent analyzes the existing allocation and fit.

**Planning + Tax**
> "What's the most tax-efficient way to save for retirement? I'm 35 years old."

→ Planning agent outlines a 30-year projection; Tax agent explains 401k, Roth IRA, and HSA tax advantages.

---

### Portfolio Analysis Tab

1. Set number of holdings (1–20)
2. Enter ticker symbols or company names with percentage weights
3. Click **Analyze Portfolio** for:
   - Donut chart (allocation breakdown)
   - Horizontal bar chart (weight comparison)
   - AI analysis: diversification assessment, risk evaluation, recommendations

Example portfolio: `AAPL 40%, MSFT 20%, BND 25%, VEA 15%`

---

### Market Overview Tab

- Enter any ticker (`AAPL`, `SPY`, `BRK-B`) **or** company name (`Apple`, `Tesla`, `Microsoft`)
- Select chart period: 1mo / 3mo / 6mo / 1y / 2y
- View: live price metrics, 52-week range bar, candlestick + volume chart, recent news headlines, AI analysis

> Changing the period dropdown updates the chart **without** re-clicking Look Up.

---

### Goal Planner Tab

Configure your goal:
- Goal type: Retirement, Emergency Fund, Home Purchase, College Fund, etc.
- Target amount, current savings, monthly contribution, timeline
- Risk profile: conservative (5%/yr) / moderate (7%/yr) / aggressive (10%/yr)

Outputs:
- Projected value vs. total contributed chart
- On-track indicator
- AI-generated personalized plan

---

### Agent Routing Reference

| Query | Agents Invoked |
|---|---|
| "What is a P/E ratio?" | Education |
| "Apple stock price today" | Market |
| "Analyze my 60/40 portfolio" | Portfolio |
| "How do I retire at 55?" | Planning |
| "Latest market news" | News |
| "Capital gains tax on ETF sale" | Tax |
| "Should I buy TSLA for my portfolio?" | Market + Portfolio |
| "Tax-efficient retirement strategy" | Planning + Tax |
| "Market outlook + investment strategy + tax implications" | Market + Planning + Tax |

---

## API Documentation

### `src/tools/market_data.py`

#### `resolve_ticker(query: str) -> Optional[str]`
Converts a ticker symbol or company name to a canonical ticker.
- Ticker-like inputs (all-caps, ≤5 chars) → validated via `yf.Ticker.fast_info`
- Company names → resolved via `yf.Search`
- Returns `None` if resolution fails

#### `get_stock_data(query: str) -> dict`
Fetches comprehensive stock data for a ticker or company name.

```python
result = get_stock_data("Apple")
# Returns:
{
    "ticker": "AAPL",
    "company_name": "Apple Inc.",
    "current_price": 175.50,
    "price_change_1d": 2.50,
    "price_change_pct_1d": 1.45,
    "market_cap": 2_800_000_000_000,
    "pe_ratio": 28.5,
    "beta": 1.2,
    "dividend_yield": 0.005,
    "week_52_high": 199.0,
    "week_52_low": 124.17,
    "history_1m": [...],   # list of OHLCV dicts
    "history_1y": [...],
    "news": [{"title": ..., "link": ..., "publisher": ...}],
    "error": None          # non-None string on failure
}
```

In-memory cache with configurable TTL (`market_data.cache_ttl_seconds` in `config.yaml`).

---

### `src/rag/retriever.py`

#### `retrieve(query, top_k=None, category=None) -> list[dict]`
Semantic search over the ChromaDB knowledge base.

```python
results = retrieve("capital gains tax", category="tax")
# Returns:
[
    {"text": "...", "source": "09_capital_gains_taxes.md", "score": 0.91, "category": "tax"},
    ...
]
```

`category` filters to one of: `"education"`, `"portfolio"`, `"market"`, `"tax"`, `"planning"`.

#### `retrieve_with_sources(query, top_k=None, category=None) -> tuple[str, list[str]]`
Returns formatted context string + list of human-readable source names for citation.

```python
context, sources = retrieve_with_sources("Roth IRA", category="tax")
# context → "[Source 1: Retirement Accounts 401K Ira (relevance: 0.93)]\n..."
# sources → ["Retirement Accounts 401K Ira", "Tax Advantaged Strategies"]
```

---

### `src/core/guardrails.py`

#### `validate_input(user_input: str) -> GuardrailResult`
Validates and sanitizes user input.

```python
result = validate_input("How do I invest $10,000?")
result.is_valid          # True
result.sanitized_input   # "How do I invest $10,000?"
result.resolved_tickers  # [] or ["AAPL"] if ticker detected
result.error_message     # "" on success
```

Blocks: inputs shorter than 3 chars, longer than 1000 chars, or containing illegal/fraud/manipulation keywords.

---

### `src/workflow/graph.py`

#### `get_graph() -> CompiledStateGraph`
Returns the compiled LangGraph workflow. Call once per process — rebuilds on each call.

#### `build_graph() -> CompiledStateGraph`
Constructs and compiles the full `StateGraph` with all nodes and edges.

---

### `src/workflow/state.py`

#### `FinanceState` (TypedDict)

| Field | Type | Description |
|---|---|---|
| `messages` | `list[BaseMessage]` | Full conversation history (with `add_messages` reducer) |
| `user_preferences` | `UserPreferences` | Risk tolerance, horizon, savings goals |
| `portfolio_context` | `list[dict]` | `[{"ticker": "AAPL", "allocation": 40.0}, ...]` |
| `resolved_tickers` | `list[str]` | Tickers extracted from current query |
| `active_agents` | `list[str]` | Agents selected by router for this turn |
| `agent_responses` | `dict[str, str]` | Per-agent responses (merge reducer for parallel writes) |
| `rag_context` | `str` | Formatted RAG context injected into agent prompts |
| `rag_sources` | `list[str]` | Human-readable source names for citation |
| `final_response` | `str` | Synthesized answer shown to the user |
| `input_valid` | `bool` | False if guardrails blocked the input |
| `guardrail_error` | `str` | Error message when input is blocked |
| `current_input` | `str` | Sanitized user input for the current turn |

---

## Running Tests

### Unit Tests (fast, ~13s — no external dependencies)

```bash
pytest tests/ --ignore=tests/integration -v
```

### Integration Tests (real ChromaDB + LangGraph pipeline)

```bash
pytest tests/integration/ -v
```

### All Tests

```bash
pytest tests/ -v
```

### With Coverage Report

```bash
pytest tests/ --cov=src --cov-report=term-missing
```

### Run a Specific Test File

```bash
pytest tests/test_guardrails.py -v
pytest tests/test_workflow.py -v
pytest tests/integration/test_graph_integration.py -v
```

### Test Suite Summary

| Suite | Tests | What's Covered |
|---|---|---|
| `test_workflow.py` | 27 | Router, guardrail, fan-out, router-node, synthesizer, build_graph |
| `test_agents.py` | 30 | All 6 agent `run()` functions, `_compute_projections` math |
| `test_guardrails.py` | 16 | Input validation, content filter, ticker extraction |
| `test_rag.py` | 27 | retrieve, format_context, retrieve_with_sources, category map |
| `test_market_data.py` | 22 | format_stock_summary, get_stock_data, resolve_ticker, _looks_like_ticker |
| `test_news_fetcher.py` | 15 | _parse_news, format_news_summary, get_market_news |
| `integration/test_graph_integration.py` | 19 | Full LangGraph pipeline end-to-end |
| `integration/test_rag_integration.py` | 19 | Real ChromaDB with category filtering |
| `integration/test_market_data_integration.py` | 19 | Full market data pipeline + cache |

---

## Troubleshooting Guide

### App won't start

**Error:** `ModuleNotFoundError: No module named 'src'`

```bash
# Run from the project root, not from inside src/
cd ai-finance-assistant
streamlit run src/web_app/app.py
```

---

**Error:** `Could not resolve authentication method. Expected one of api_key, auth_token...`

Your `ANTHROPIC_API_KEY` is not being loaded. Check:

```bash
# Verify the key is in .env
cat .env | grep ANTHROPIC

# Verify the key starts with sk-ant-
echo $ANTHROPIC_API_KEY
```

If the key is correct, the `lru_cache` on `get_settings()` may have cached a stale empty value. **Restart the app** completely (`Ctrl+C` → `streamlit run ...`).

---

### RAG issues

**Error:** `ChromaDB collection is empty. Run ingest first.`

```bash
python -m src.rag.ingest
```

If the collection exists but seems stale (after editing documents):

```bash
python -m src.rag.ingest --force
```

---

**Error:** `ModuleNotFoundError: No module named 'langchain.text_splitter'`

The `text_splitter` module moved to a separate package in LangChain 0.3+:

```bash
pip install langchain-text-splitters
```

---

### Market data issues

**Problem:** Entering a company name like "Apple" shows "No data found"

Make sure you've restarted the app after recent code changes (hot-reload is disabled). The `resolve_ticker()` function routes company names through `yf.Search` — this requires the latest version of `market_data.py` to be loaded.

---

**Problem:** Market data is stale / not updating

The in-memory cache TTL is 5 minutes by default. To reduce it:

```yaml
# config.yaml
market_data:
  cache_ttl_seconds: 60  # refresh every minute
```

Restart the app after changing `config.yaml`.

---

### LangSmith tracing not appearing

1. Confirm `LANGCHAIN_TRACING_V2=true` in `.env`
2. Confirm `LANGCHAIN_API_KEY` is set and valid
3. Check the project name matches: `LANGCHAIN_PROJECT=ai-finance-assistant`
4. Visit [smith.langchain.com](https://smith.langchain.com) and look under the `ai-finance-assistant` project

---

### Streamlit warnings

**Warning:** `` `label` got an empty value ``

Cosmetic warning only — does not affect functionality. The app uses `label_visibility="collapsed"` for cleaner UI layout.

---

**Warning:** `Failed to multipart ingest runs: Connection error`

LangSmith can't reach its API. This happens in restricted network environments (VPNs, corporate proxies). Disable tracing if not needed:

```env
LANGCHAIN_TRACING_V2=false
```

---

**Warning:** `ModuleNotFoundError: No module named 'torchvision'`

Suppressed by `.streamlit/config.toml`:

```toml
[server]
fileWatcherType = "none"
```

If you still see it, verify the file exists at `.streamlit/config.toml`.

---

### Slow first response

The embedding model (`all-MiniLM-L6-v2`, ~90 MB) is downloaded and loaded into memory on first use. Subsequent requests are fast. Pre-warm by running:

```bash
python -m src.rag.ingest
```

---

### Tests failing

**Error:** `AssertionError` in agent tests after changing system prompts

Some tests assert on specific keywords in agent responses (e.g. `"error" in result.lower()`). If you significantly changed a system prompt, verify the test expectations still match.

**Error:** `Connection refused` in integration tests

Integration tests mock all external APIs — no real network calls are made. If you see connection errors, check that all `patch` decorators are applied correctly, or run with `-v` to identify which test is failing.

---

## Docker Deployment

```bash
# Build
docker build -t ai-finance-assistant .

# Run
docker run -p 8501:8501 \
  -e ANTHROPIC_API_KEY=sk-ant-... \
  -e LANGCHAIN_API_KEY=lsv2_pt_... \
  -e LANGCHAIN_TRACING_V2=true \
  -e LANGCHAIN_PROJECT=ai-finance-assistant \
  ai-finance-assistant
```

Open [http://localhost:8501](http://localhost:8501)

---

## Project Structure

```
ai-finance-assistant/
├── src/
│   ├── agents/
│   │   ├── base.py             # LLM builder, retry logic, conversation context
│   │   ├── router.py           # Intent classifier — selects agent(s) to invoke
│   │   ├── education_agent.py  # Financial concepts, definitions, beginner education
│   │   ├── portfolio_agent.py  # Asset allocation, diversification, risk analysis
│   │   ├── market_agent.py     # Live stock data, trend analysis (yFinance)
│   │   ├── planning_agent.py   # Savings projections, retirement, goal guidance
│   │   ├── news_agent.py       # Financial news synthesis and contextualization
│   │   └── tax_agent.py        # Tax concepts, capital gains, retirement accounts
│   ├── workflow/
│   │   ├── graph.py            # LangGraph StateGraph — nodes, edges, fan-out
│   │   └── state.py            # FinanceState TypedDict + reducers
│   ├── rag/
│   │   ├── ingest.py           # Load → chunk → embed → ChromaDB (with categories)
│   │   └── retriever.py        # Semantic search, category filter, source attribution
│   ├── tools/
│   │   ├── market_data.py      # yFinance wrapper (ticker + company name)
│   │   └── news_fetcher.py     # Financial news headlines
│   ├── core/
│   │   ├── config.py           # Pydantic-settings from .env + config.yaml
│   │   └── guardrails.py       # Input validation, content filter, ticker resolution
│   ├── utils/
│   │   └── helpers.py          # Logging factory, formatting utilities
│   └── web_app/
│       └── app.py              # Streamlit app — 4 tabs
├── data/
│   ├── knowledge_base/         # 50 .md financial education documents
│   └── chroma_db/              # ChromaDB persistent storage (auto-created)
├── tests/
│   ├── conftest.py             # Shared fixtures and state factory
│   ├── test_guardrails.py      # Unit: input validation
│   ├── test_workflow.py        # Unit: graph nodes, router, fan-out
│   ├── test_agents.py          # Unit: all 6 agents + planning math
│   ├── test_rag.py             # Unit: retriever, category map
│   ├── test_market_data.py     # Unit: market data pipeline
│   ├── test_news_fetcher.py    # Unit: news fetching and parsing
│   └── integration/
│       ├── test_graph_integration.py         # Full LangGraph pipeline
│       ├── test_rag_integration.py           # Real ChromaDB + category filter
│       └── test_market_data_integration.py   # Full market data + cache
├── docs/
│   ├── architecture.md         # Component diagrams, state schema, error handling
│   ├── workflows.md            # Node-by-node execution trace, LangSmith structure
│   └── technical_design.md    # Architecture decisions, agent protocol, RAG details, performance
├── .streamlit/
│   └── config.toml             # fileWatcherType=none (suppresses torchvision warnings)
├── config.yaml                 # Non-secret app configuration
├── .env.example                # Environment variable template
├── requirements.txt
├── Dockerfile
├── run.py                      # App entrypoint — initializes RAG then launches Streamlit
└── README.md
```

---

## Disclaimer

This AI Finance Assistant provides **financial education only** and does not constitute professional financial advice. Always consult a licensed financial advisor before making investment decisions.
