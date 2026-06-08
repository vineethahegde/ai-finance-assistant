# Workflow Documentation

## LangGraph Workflow Details

### Graph Execution Flow

```
START
  │
  ▼
guardrail_node
  │  Reads last HumanMessage from state["messages"]
  │  Runs validate_input() → GuardrailResult
  │  Updates: input_valid, guardrail_error, current_input, resolved_tickers
  │
  ├─► [if NOT valid] → blocked_node → END
  │     Returns guardrail error as final_response
  │
  └─► [if valid] → router_node
                    │  Calls route(current_input) → LLM classifies intent
                    │  Pre-fetches RAG context if education/planning/tax selected
                    │  Updates: active_agents, rag_context
                    │
                    └─► fan_out() → Send() to each active agent (parallel)
                          │
                          ├─► agent_education → run() → update agent_responses
                          ├─► agent_portfolio → run() → update agent_responses
                          ├─► agent_market    → run() → update agent_responses
                          ├─► agent_planning  → run() → update agent_responses
                          ├─► agent_news      → run() → update agent_responses
                          └─► agent_tax       → run() → update agent_responses
                                │ (all complete)
                                ▼
                          synthesizer_node
                            │  Merges agent_responses
                            │  Adds disclaimer
                            │  Updates: final_response, messages (AIMessage appended)
                            │
                            └─► END
```

### State Reducers

- `messages`: Uses `add_messages` reducer — new messages APPEND to existing list (not overwrite)
- All other fields: Last-write-wins (each node overwrites what it updates)

---

## Query Examples and Agent Routing

### Single Agent Queries

**"What is dollar-cost averaging?"**
- Router: `["education"]`
- RAG fetched: Yes (searches knowledge base for DCA)
- Market data: No

**"What is Tesla's stock price?"**
- Router: `["market"]`
- Guardrail: Detects "Tesla" → resolved to "TSLA"
- Market data: Fetches TSLA data from yFinance
- RAG: No

**"Help me plan for retirement in 20 years"**
- Router: `["planning"]`
- User preferences from state (risk tolerance, monthly savings)
- RAG: Yes (retrieves retirement planning docs)
- Pre-computed projections included in prompt

**"What is the difference between a Roth IRA and Traditional IRA?"**
- Router: `["tax"]` or `["education"]` (both appropriate)
- RAG: Yes (retrieves retirement account docs)

**"What's happening in financial news?"**
- Router: `["news"]`
- Fetches SPY or market-general news via yFinance
- RAG: No

### Multi-Agent Queries

**"Should I add Apple to my portfolio given my 60/40 allocation?"**
- Router: `["market", "portfolio"]`
- Market agent: Fetches AAPL data
- Portfolio agent: Analyzes existing portfolio + new addition
- Synthesizer: Presents both perspectives with headers

**"How do I plan for retirement while minimizing taxes?"**
- Router: `["planning", "tax"]`
- Planning agent: Projection calculations, savings strategies
- Tax agent: 401k vs Roth, capital gains, RMDs
- Synthesizer: Integrated retirement + tax perspective

**"What are Tesla's recent news and how does it affect growth ETF investors?"**
- Router: `["news", "market", "education"]`
- News agent: Tesla-specific news from yFinance
- Market agent: TSLA price/fundamentals
- Education agent: Explains growth ETF impact
- Synthesizer: Three-section combined response

---

## LangSmith Trace Structure

For a typical multi-agent query, the LangSmith trace looks like:

```
[LangGraph Run] ─────────────────────────── ~8-15s
  ├── guardrail_node ─────────────────────── ~50ms
  ├── router_node ────────────────────────── ~2-3s (LLM call)
  │     └── ChatAnthropic ─────────────────── ~1-2s
  ├── agent_market (parallel) ─────────────── ~4-6s
  │     └── ChatAnthropic ─────────────────── ~3-5s
  ├── agent_planning (parallel) ───────────── ~4-6s
  │     └── ChatAnthropic ─────────────────── ~3-5s
  └── synthesizer_node ───────────────────── ~20ms
```

Parallel agents execute concurrently — total latency ≈ max(agent latencies), not sum.

---

## Guardrail Workflow

```
validate_input(user_text)
  │
  ├─► LENGTH CHECK
  │     if len < 3: return invalid("too short")
  │     if len > 1000: return invalid("too long")
  │
  ├─► CONTENT FILTER
  │     Regex match against blocked patterns:
  │     - pump.and.dump, insider.trading, market.manipulation
  │     - fraud, launder, scam, illegal
  │     if match: return invalid("outside scope")
  │
  ├─► TICKER/COMPANY RESOLUTION (non-blocking)
  │     Extract uppercase tokens from input
  │     For each candidate (max 5):
  │       1. Try direct yFinance lookup (ticker-like strings)
  │       2. Fall back to yf.Search(candidate).quotes
  │       Append valid tickers to resolved_tickers list
  │
  └─► SANITIZE
        Collapse multiple whitespace → return valid GuardrailResult
```

Note: Ticker resolution is best-effort. Failure to resolve does NOT invalidate input — agents can still answer the query without a resolved ticker.

---

## RAG Retrieval Workflow

```
retrieve_and_format(query)
  │
  ├─► Embed query: HuggingFaceEmbeddings.embed_query(query)
  │     Model: all-MiniLM-L6-v2 (local, no API key)
  │     Output: 384-dim embedding vector
  │
  ├─► ChromaDB query:
  │     collection.query(query_embeddings=[...], n_results=5)
  │     Metric: cosine similarity (hnsw:space=cosine)
  │
  ├─► Format results:
  │     For each chunk:
  │       Source: "02_stocks_basics.md" → "Stocks Basics"
  │       Score: 1 - cosine_distance
  │       Format: "[Source 1: Stocks Basics (relevance: 0.92)]\n{chunk_text}"
  │
  └─► Return: formatted context string with source attribution
```

---

## Market Data Workflow

```
get_stock_data(query="Apple" OR "AAPL")
  │
  ├─► resolve_ticker(query)
  │     ├─► If looks like ticker (1-5 uppercase): try yf.Ticker(query).fast_info
  │     └─► Else: yf.Search(query, max_results=5).quotes[0]["symbol"]
  │
  ├─► Check in-memory cache (TTL: 5 min)
  │     Cache hit → return cached data
  │
  ├─► Fetch from yFinance (with tenacity retry):
  │     ticker.info           → fundamentals
  │     ticker.history("1mo") → 1-month price history
  │     ticker.history("1y")  → 52-week range calculation
  │     ticker.news[:5]       → recent headlines
  │
  ├─► Store in cache
  │
  └─► Return structured dict
        {ticker, company_name, sector, current_price, pe_ratio,
         market_cap, beta, dividend_yield, price_change_*, history_*, news}
```
