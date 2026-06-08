# Architecture: AI Finance Assistant

## System Overview

The AI Finance Assistant is a multi-agent system built on LangGraph, where a routing agent classifies user intent and dispatches to one or more specialized agents — all wired through a typed LangGraph StateGraph with persistent conversational memory.

---

## Component Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│  STREAMLIT UI (src/web_app/app.py)                              │
│  ┌──────────┐  ┌──────────────┐  ┌──────────────┐  ┌────────┐  │
│  │  Chat    │  │  Portfolio   │  │  Market      │  │  Goal  │  │
│  │  Tab     │  │  Analysis    │  │  Overview    │  │ Planner│  │
│  └────┬─────┘  └──────┬───────┘  └──────┬───────┘  └───┬────┘  │
└───────┼───────────────┼─────────────────┼──────────────┼────────┘
        │               │                 │              │
        └───────────────┴────────┬────────┴──────────────┘
                                 │ LangGraph .invoke(state)
                                 ▼
┌─────────────────────────────────────────────────────────────────┐
│  LANGGRAPH WORKFLOW (src/workflow/graph.py)                      │
│                                                                  │
│  START → guardrail_node ──► [blocked_node] ──► END             │
│                    │                                             │
│                    ▼ (valid)                                     │
│              router_node                                         │
│              (Claude classifies intent + pre-fetches RAG)        │
│                    │                                             │
│                    ▼ Send() fan-out to selected agents           │
│      ┌─────────────────────────────────────────────┐            │
│      │ agent_education │ agent_market │ agent_tax   │ (parallel) │
│      │ agent_portfolio │ agent_news   │ agent_plan  │            │
│      └─────────────────────────────────────────────┘            │
│                    │ (all → synthesizer)                         │
│                    ▼                                             │
│              synthesizer_node ──► END                            │
└─────────────────────────────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────┐
│  TOOLS & DATA SOURCES                     │
│  ┌────────────┐  ┌──────────────────────┐ │
│  │  ChromaDB  │  │  yFinance API        │ │
│  │  (RAG)     │  │  (market_data.py)    │ │
│  │            │  │  - current price     │ │
│  │  50 docs   │  │  - historical data   │ │
│  │  indexed   │  │  - news headlines    │ │
│  │  locally   │  │  - company name OR   │ │
│  └────────────┘  │    ticker lookup     │ │
│                  └──────────────────────┘ │
└───────────────────────────────────────────┘
        │
        ▼
┌──────────────────┐
│  LANGSMITH       │
│  (Tracing)       │
│  - per-node      │
│    latency       │
│  - token counts  │
│  - I/O logging   │
└──────────────────┘
```

---

## LangGraph State (`FinanceState`)

```python
class FinanceState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]  # conversation history
    user_preferences: UserPreferences                      # risk, horizon, savings
    portfolio_context: list[dict]                          # user's holdings
    resolved_tickers: list[str]                            # validated ticker symbols
    active_agents: list[str]                               # agents for this turn
    agent_responses: dict[str, str]                        # per-agent outputs
    rag_context: str                                        # retrieved KB chunks
    final_response: str                                     # merged final answer
    input_valid: bool                                       # passed guardrails?
    guardrail_error: str                                    # error if not valid
    current_input: str                                      # sanitized user input
```

State flows through the entire graph. Each node receives the full state and returns a dict of fields to update. The `messages` field uses LangChain's `add_messages` reducer, which appends new messages rather than overwriting.

---

## Input Guardrails (`core/guardrails.py`)

Three sequential checks on every user message:

1. **Length validation**: Reject if < 3 chars or > 1,000 chars
2. **Content filter**: Regex block list for fraud, manipulation, illegal topics
3. **Ticker/company resolution**: Extract uppercase tokens → attempt yFinance direct lookup → fall back to `yf.Search()` company name search

If any check fails, the graph short-circuits to `blocked_node` which returns the error message directly.

---

## Router Agent (`agents/router.py`)

A Claude Sonnet call with a carefully designed system prompt:
- Lists all 6 agent names with descriptions
- Asks for a JSON `{"agents": [...]}` response
- Enforces maximum 3 agents per query
- Falls back to `["education"]` on any error (robust default)

The router also pre-fetches RAG context for agents that use it (education, planning, tax) to avoid duplicate embedding lookups.

---

## Agent Architecture

Each agent follows the same pattern:

```python
def run(state: FinanceState) -> str:
    user_input = state["current_input"]
    # Gather relevant state (RAG, market data, portfolio, etc.)
    # Build prompt
    return invoke_agent(SYSTEM_PROMPT, user_content)
```

`invoke_agent` calls Claude with retry logic (tenacity: 3 attempts, exponential backoff).

### Agent — Data Sources

| Agent | RAG | yFinance | News |
|-------|-----|---------|------|
| Education | ✅ | ❌ | ❌ |
| Portfolio | ❌ | ❌ | ❌ |
| Market | ❌ | ✅ | ✅ |
| Planning | ✅ | ❌ | ❌ |
| News | ❌ | ✅ (news) | ✅ |
| Tax | ✅ | ❌ | ❌ |

---

## Multi-Agent Fan-Out

LangGraph's `Send()` API is used to invoke all selected agents in parallel:

```python
def fan_out(state: FinanceState) -> list[Send]:
    return [Send(f"agent_{name}", state) for name in state["active_agents"]]
```

Each agent runs independently in parallel threads. All agent nodes have edges to `synthesizer_node`, which runs after ALL selected agents complete (LangGraph manages this automatically).

---

## RAG Pipeline (`rag/`)

### Ingestion (`ingest.py`)
1. `DirectoryLoader` loads 50 `.md` files from `data/knowledge_base/`
2. `RecursiveCharacterTextSplitter` splits at `\n## → \n### → \n\n → \n → " "`
3. `HuggingFaceEmbeddings(all-MiniLM-L6-v2)` runs locally — no API key required
4. ChromaDB PersistentClient indexes in batches of 100
5. Collection persisted to `data/chroma_db/`

### Retrieval (`retriever.py`)
1. Embed query with same model
2. `collection.query()` with cosine distance
3. Top-k=5 results returned with source file and similarity score
4. Formatted with source attribution for the LLM prompt

---

## Market Data Flow (`tools/market_data.py`)

```
User query: "Apple" or "AAPL"
    ↓
resolve_ticker()
    ├─► Direct yFinance lookup: yf.Ticker("AAPL").fast_info  [if ticker-like]
    └─► Company search: yf.Search("Apple").quotes            [if not found]
    ↓
get_stock_data(ticker)
    ├─► Check in-memory cache (TTL: 5 min)
    └─► Fetch: .info, .history("1mo"), .history("1y"), .news
    ↓
format_stock_summary(data) → markdown string for LLM prompt
```

---

## LangSmith Integration

LangSmith tracing is enabled by setting environment variables in `config.py`:

```python
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_ENDPOINT"] = "https://api.smith.langchain.com"
os.environ["LANGCHAIN_PROJECT"] = "ai-finance-assistant"
os.environ["LANGCHAIN_API_KEY"] = self.langchain_api_key
```

LangChain/LangGraph automatically trace every:
- LLM call (Claude Sonnet) — input, output, token count, latency
- LangGraph node execution — node name, state input/output, latency
- Tool calls (if any use LangChain tool wrappers)

View traces at [smith.langchain.com](https://smith.langchain.com) under the `ai-finance-assistant` project.

---

## Error Handling Strategy

| Layer | Error Type | Handling |
|-------|-----------|---------|
| Guardrails | Invalid input | Return structured error, short-circuit graph |
| Router | LLM failure | Fall back to `["education"]` |
| Agent | LLM failure | Tenacity retry (3x) → friendly error message |
| Market data | API timeout | Tenacity retry (3x) → `{"error": ...}` dict |
| RAG retrieval | DB not ready | Return empty list; agent proceeds without context |
| Synthesizer | Empty responses | Return "couldn't generate a response" fallback |
| UI | Graph failure | Catch exception, display error in chat |
