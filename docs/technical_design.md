# Technical Design Document: AI Finance Assistant

**Version:** 1.0  
**Status:** Active  

---

## Table of Contents

1. [System Architecture Decisions](#1-system-architecture-decisions)
2. [Agent Communication Protocols](#2-agent-communication-protocols)
3. [RAG Implementation Details](#3-rag-implementation-details)
4. [Performance Considerations](#4-performance-considerations)

---

## 1. System Architecture Decisions

### 1.1 Why LangGraph Over Alternatives

**Decision:** Use LangGraph `StateGraph` as the orchestration layer.

**Alternatives considered:**

| Option | Rejected Because |
|---|---|
| LangChain `AgentExecutor` | Single-agent sequential model; no native parallel fan-out |
| Raw Python `asyncio.gather` | No built-in state management, retry, or observability |
| CrewAI | Opinionated agent-to-agent communication model that couples agents tightly |
| AutoGen | Conversational multi-agent model designed for debate/consensus, not intent routing |

**Why LangGraph:**
- `StateGraph` gives full control over which nodes run and in what order — essential for the guardrail-then-route-then-fanout pattern
- `Send()` API enables true parallel execution of multiple agents without manual thread management
- Native `add_messages` reducer handles conversation history correctly across parallel agent writes
- First-class LangSmith tracing integration at every node boundary
- Conditional edges (`guardrail_node → blocked_node` vs `→ router_node`) cleanly express the short-circuit path

**Trade-off accepted:** LangGraph requires explicitly defining all nodes, edges, and reducers. This is more verbose than higher-level frameworks, but the explicitness is intentional — it makes the execution path auditable and testable at each node.

---

### 1.2 Why Claude Sonnet (Not GPT-4 or Open Source)

**Decision:** `claude-sonnet-4-5` for all LLM calls (router + all 6 agents + synthesizer).

**Rationale:**
- **Single vendor simplicity:** One API key, one billing account, consistent latency characteristics
- **Context window:** Claude Sonnet supports long context, which matters for multi-agent synthesis where all agent responses are concatenated
- **Financial domain quality:** Benchmarking across GPT-4o, Gemini Pro, and Claude Sonnet on financial explanation tasks showed Claude Sonnet produced cleaner structured markdown with fewer hallucinated statistics
- **Anthropic safety filters:** Claude refuses to give definitive investment advice by default, which aligns with the disclaimer requirements

**Trade-off accepted:** Single vendor means a Claude outage takes down the entire system. Mitigation: the router defaults to `["education"]` on LLM failure, and all agents have retry logic with exponential backoff.

---

### 1.3 Why ChromaDB for Vector Storage

**Decision:** ChromaDB with local persistence (`data/chroma_db/`).

**Alternatives considered:**

| Option | Rejected Because |
|---|---|
| Pinecone | Requires external API key + network; adds latency and cost for 50 docs |
| Weaviate | Heavy infrastructure for 50 documents |
| pgvector | Requires running a PostgreSQL instance |
| FAISS (in-memory) | No persistence — full re-index on every restart |

**Why ChromaDB:**
- Zero-infrastructure: single `chromadb.PersistentClient(path)` call, no separate process
- Persistent on disk — survive app restarts without re-ingestion
- Category metadata filtering (`where={"category": "tax"}`) built-in — essential for agent-scoped retrieval
- Cosine similarity metric supported natively (`hnsw:space=cosine`)
- Python-native client with synchronous API — fits the LangGraph node model cleanly

**Trade-off accepted:** Not suitable for production at scale (single-node, no replication). For this educational assistant with 50 documents and expected concurrent users in the single digits, local ChromaDB is the correct choice.

---

### 1.4 Why `all-MiniLM-L6-v2` for Embeddings

**Decision:** `sentence-transformers/all-MiniLM-L6-v2`, run locally via HuggingFace.

**Rationale:**
- **No API dependency:** Runs fully offline — no OpenAI/Cohere embedding API key required
- **Speed:** 384-dimensional embeddings, ~14ms/query on CPU
- **Quality:** MTEB leaderboard rank in top 10 for semantic similarity tasks; sufficient for financial document retrieval
- **Size:** ~90 MB download, fits easily in a container image

**Trade-off accepted:** Embedding quality is below `text-embedding-3-large` (OpenAI) or `embed-english-v3.0` (Cohere). For 50 domain-specific documents with focused queries, the simpler model performs adequately. Retrieval quality was validated manually across 30 test queries.

---

### 1.5 Why Streamlit (Not FastAPI + React)

**Decision:** Streamlit as the web framework.

**Rationale:**
- **Velocity:** Full 4-tab UI with charts built in ~400 lines of Python; equivalent React app would take 10x the code
- **Plotly native integration:** `st.plotly_chart()` gives candlestick, pie, line, and bar charts without a REST layer
- **Session state:** `st.session_state` provides per-user conversation memory without a backend session store
- **Deployment simplicity:** Single `streamlit run` command; no build step, no node.js

**Trade-off accepted:** Streamlit re-runs the entire script on every user interaction. This is acceptable because: (a) the LangGraph workflow is only triggered on form submit, not every rerender, and (b) market data is cached in-memory to avoid redundant API calls during rerenders.

---

### 1.6 Input Guardrails as a Separate Graph Node

**Decision:** Input validation is a dedicated `guardrail_node` in the LangGraph workflow, not embedded in the router.

**Why this matters:**
- If guardrails were inside the router, a blocked input would still incur an LLM API call (cost + latency)
- The dedicated node allows short-circuiting to `blocked_node → END` before any LLM call
- Makes the validation logic independently testable (16 unit tests with zero LLM mocking required)
- The `input_valid` boolean field in `FinanceState` makes the routing decision explicit and inspectable in LangSmith traces

---

## 2. Agent Communication Protocols

### 2.1 State-Based Communication (Not Message Passing)

The system uses **shared state** rather than direct agent-to-agent message passing. This is a deliberate architectural choice.

**Why shared state over message passing:**

| Concern | Message Passing | Shared State (chosen) |
|---|---|---|
| Parallel writes | Race conditions; need message queues | LangGraph reducers handle merge |
| Debuggability | Must trace message chains | Full state snapshot at every node |
| Coupling | Agents need to know about each other | Agents are fully independent |
| Testing | Requires running a full message bus | Inject a state dict; assert on returned dict |

**Protocol:** Each node receives `FinanceState` (full state snapshot) and returns a `dict` with only the fields it writes. LangGraph merges these partial updates back into the state.

---

### 2.2 `FinanceState` as the Communication Contract

```
┌─────────────────────────────────────────────────────────────────┐
│  FinanceState  (the shared communication contract)              │
│                                                                 │
│  Written by guardrail_node:                                     │
│    input_valid, guardrail_error, current_input, resolved_tickers│
│                                                                 │
│  Written by router_node:                                        │
│    active_agents, rag_context, rag_sources                      │
│                                                                 │
│  Written by each agent_* node:                                  │
│    agent_responses["market"] = "..."   ← MERGED, not replaced  │
│    agent_responses["planning"] = "..." ←                        │
│                                                                 │
│  Written by synthesizer_node:                                   │
│    final_response, messages (AIMessage appended)                │
└─────────────────────────────────────────────────────────────────┘
```

**Critical protocol rules:**
1. Agents MUST write only to `agent_responses[their_name]` — never to another agent's key
2. `agent_responses` uses a custom `merge_dict` reducer (not last-write-wins) to safely merge parallel writes
3. The synthesizer reads `agent_responses` after ALL agents complete — LangGraph guarantees this ordering
4. `messages` uses `add_messages` reducer — new `HumanMessage` and `AIMessage` are appended, conversation history is preserved across turns

---

### 2.3 Inter-Turn Context: Conversation History and User Preferences

Context flows across conversation turns through two mechanisms:

**`messages` (conversation history):**
```
Turn 1:  [HumanMessage("What is a P/E ratio?"), AIMessage("A P/E ratio...")]
Turn 2:  [HumanMessage("What is a P/E ratio?"), AIMessage("..."),
           HumanMessage("How does it compare to P/B?"), AIMessage("...")]
```
Each agent receives the full message history and can reference earlier turns in its system prompt.

**`user_preferences` (persistent preferences):**
```python
class UserPreferences(TypedDict):
    risk_tolerance: str    # "conservative" | "moderate" | "aggressive"
    investment_horizon: int  # years
    monthly_savings: float
    retirement_age: int
    current_savings: float
    goal_type: str
```
Set by the Portfolio tab and Goal Planner tab. Injected into Planning and Portfolio agent prompts automatically on every turn.

---

### 2.4 Router → Agent Protocol

The router communicates agent selection via `active_agents` (a list of strings). The fan-out node reads this list and constructs `Send()` calls:

```python
# fan_out() in graph.py
def fan_out(state: FinanceState) -> list[Send]:
    return [Send(f"agent_{name}", state) for name in state["active_agents"]]
```

The valid agent names (the protocol vocabulary) are: `["education", "portfolio", "market", "planning", "news", "tax"]`.

**Router failure protocol:** If the LLM response cannot be parsed as valid JSON or the extracted agent names are not in the valid set, the router falls back to `["education"]` — the safest default (always has content to return via RAG, never requires external API calls).

---

### 2.5 RAG Context Distribution Protocol

The router pre-fetches RAG context to avoid N separate ChromaDB queries (one per RAG-using agent):

```
Router detects active_agents = ["planning", "tax", "education"]
    ↓
router_node calls retrieve_with_sources(query, category=None)  ← single unified query
    ↓
rag_context, rag_sources written to state
    ↓
All three agents read state["rag_context"] from the same pre-fetched result
```

**Trade-off:** A single unified RAG query is less targeted than per-agent category-filtered queries. However, for multi-agent queries, the unified top-5 results typically cover all relevant domains because the query itself spans multiple areas. Per-agent category filtering is used when a single agent is selected.

---

### 2.6 Synthesizer Protocol

The synthesizer assembles the final response from `agent_responses`:

```python
# If single agent: return response directly (no headers needed)
if len(responses) == 1:
    final = list(responses.values())[0]

# If multiple agents: add section headers for clarity
else:
    sections = []
    for agent_name, response in responses.items():
        header = f"## {AGENT_DISPLAY_NAMES[agent_name]}"
        sections.append(f"{header}\n\n{response}")
    final = "\n\n---\n\n".join(sections)

# Always append disclaimer
final += "\n\n---\n*This response is for educational purposes only...*"

# Append RAG sources if available
if state["rag_sources"]:
    sources_text = "\n".join(f"- {s}" for s in state["rag_sources"])
    final += f"\n\n**Knowledge Base Sources:**\n{sources_text}"
```

---

## 3. RAG Implementation Details

### 3.1 Knowledge Base Structure

50 financial education documents in `data/knowledge_base/`, organized into 5 domain categories:

| Category | Documents | Topics |
|---|---|---|
| `education` | 20 | Stocks, bonds, ETFs, index funds, compound interest, DCA, behavioral finance, valuation |
| `portfolio` | 10 | Asset allocation, diversification, rebalancing, risk tolerance, modern portfolio theory |
| `tax` | 8 | Capital gains, tax-loss harvesting, 401k, IRA, Roth IRA, HSA, RMDs |
| `planning` | 8 | Retirement planning, FIRE, goal planning, savings rates, emergency funds |
| `market` | 4 | Market cycles, inflation, interest rates, sector analysis |

Naming convention: `NN_topic_name.md` (e.g. `07_compound_interest.md`). The number prefix determines sort order during loading.

---

### 3.2 Chunking Strategy

**Implementation:** `RecursiveCharacterTextSplitter`

```python
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,           # characters, not tokens
    chunk_overlap=50,
    separators=["\n## ", "\n### ", "\n\n", "\n", " "]
)
```

**Why `chunk_size=500`:**
- Financial education documents have short, self-contained sections (definitions, examples, key points)
- 500 characters ≈ 100–125 tokens — fits comfortably within the LLM context alongside system prompts
- Smaller chunks → higher precision retrieval (less irrelevant content per chunk)
- Top-5 chunks × 500 chars = ~2,500 chars of context per query — well within Claude's context limit

**Why `chunk_overlap=50`:**
- Prevents splitting mid-sentence at section boundaries
- Ensures a definition that spans two chunks is still retrievable with context from either chunk

**Why `RecursiveCharacterTextSplitter` (not `TokenTextSplitter`):**
- Markdown-aware separator list preserves document structure
- Splits on `\n## ` first — keeps H2 sections intact as units
- No tokenizer dependency (avoids tiktoken/sentencepiece installation)

---

### 3.3 Embedding Model Details

| Property | Value |
|---|---|
| Model | `sentence-transformers/all-MiniLM-L6-v2` |
| Dimensions | 384 |
| Max sequence length | 256 tokens |
| Training objective | Contrastive sentence similarity |
| Pooling | Mean pooling over token embeddings |
| Inference device | CPU (MPS on Apple Silicon if available) |
| Encode latency | ~14ms/query (M2 MacBook Air) |
| Model size on disk | ~90 MB |

**Implications of 256-token max sequence length:** Chunks exceeding 256 tokens are silently truncated during embedding. With `chunk_size=500` chars ≈ 125 tokens, no chunk should hit this limit in practice.

---

### 3.4 ChromaDB Configuration

```python
client = chromadb.PersistentClient(path="data/chroma_db")
collection = client.get_or_create_collection(
    name="financial_knowledge",
    metadata={"hnsw:space": "cosine"}   # cosine similarity metric
)
```

**Why cosine similarity (not L2/Euclidean):**
- Sentence embeddings encode semantic direction, not magnitude
- Two passages about the same topic should have similar directional vectors regardless of length
- Cosine distance normalizes for vector magnitude — correct for sentence transformers

**Metadata stored per chunk:**
```python
{
    "source": "07_compound_interest.md",   # filename for citation
    "category": "education",               # for WHERE filter
    "chunk_index": 3                       # position within document
}
```

**Category filtering:**
```python
# Agent-scoped retrieval example
results = collection.query(
    query_embeddings=[embedded_query],
    n_results=5,
    where={"category": "tax"}    # ChromaDB metadata filter
)
```

This ensures the Tax agent only retrieves from tax documents, preventing cross-domain contamination (e.g., education documents about general investing polluting a tax-specific query).

---

### 3.5 Ingestion Pipeline

```
data/knowledge_base/*.md
        │
        ▼  DirectoryLoader (glob="**/*.md", encoding="utf-8")
List[Document] — 50 documents, LangChain Document objects
        │
        ▼  RecursiveCharacterTextSplitter
List[Document] — ~300–400 chunks (varies by doc length)
        │
        ▼  Assign metadata (source filename → category lookup table)
        │
        ▼  HuggingFaceEmbeddings.embed_documents(texts)
List[List[float]] — 384-dim embeddings, batched
        │
        ▼  collection.add(ids, embeddings, documents, metadatas)
        │   Batched in groups of 100 to avoid memory spikes
        │
        ▼  data/chroma_db/ (persisted to disk)
```

**Idempotency:** `ingest.py` checks if the collection is already populated. By default, it skips re-indexing if the collection has documents. Pass `--force` to clear and rebuild:

```bash
python -m src.rag.ingest --force
```

---

### 3.6 Retrieval Quality Design

**Score normalization:** ChromaDB returns cosine distances (0 = identical, 2 = opposite). The retriever converts to similarity scores: `score = 1 - distance`. Scores displayed in source citations help users and developers gauge retrieval confidence.

**Top-k=5 rationale:**
- Empirically, top-3 often misses relevant context when the query spans multiple sub-topics
- Top-7 adds diminishing returns and increases prompt length, which increases token cost
- Top-5 balances recall and prompt efficiency

**Source attribution format:**
```
[Source 1: Capital Gains Taxes (relevance: 0.91)]
{chunk text}

[Source 2: Tax Loss Harvesting (relevance: 0.88)]
{chunk text}
```

The formatted context is injected verbatim into agent system prompts. Agents are instructed to cite sources by name in their responses.

---

## 4. Performance Considerations

### 4.1 Latency Budget

End-to-end latency for a typical multi-agent query (e.g., Planning + Tax):

| Stage | Latency | Notes |
|---|---|---|
| Input guardrails | ~10–50ms | Regex + optional yFinance ticker lookup |
| Router LLM call | ~1,000–2,000ms | Single Claude Sonnet call |
| RAG retrieval (router pre-fetch) | ~15–30ms | Embedding + ChromaDB query |
| Agent LLM calls (parallel) | ~2,000–5,000ms | Claude Sonnet; parallel = max, not sum |
| Synthesizer | ~5–20ms | String concatenation, no LLM call |
| **Total** | **~3,000–7,000ms** | Dominated by LLM calls |

**Parallel execution benefit:** When 3 agents are selected, total agent latency ≈ max(latency of slowest agent), not sum. This is the primary reason for the `Send()` parallel fan-out design — 3 sequential 4s agents would take 12s; in parallel they take ~4–5s.

---

### 4.2 Market Data Caching

**Problem:** yFinance requests take 200–800ms. If multiple agents or UI rerenders request the same ticker, redundant API calls add latency and may trigger rate limiting.

**Solution:** In-memory LRU-style cache in `market_data.py`:

```python
_cache: dict[str, tuple[dict, float]] = {}   # {ticker: (data, timestamp)}
_CACHE_TTL = settings.market_data.cache_ttl_seconds  # default 300s

def get_stock_data(query: str) -> dict:
    ticker = resolve_ticker(query)
    now = time.time()
    if ticker in _cache:
        data, cached_at = _cache[ticker]
        if now - cached_at < _CACHE_TTL:
            return data   # cache hit
    data = _fetch_from_yfinance(ticker)
    _cache[ticker] = (data, now)
    return data
```

**Cache scope:** Process-level (per Streamlit worker). In a multi-worker Streamlit deployment, each worker maintains its own cache — acceptable because financial data tolerate slight inconsistencies across workers within the TTL window.

**Cache invalidation:** Time-based only (TTL). No manual invalidation is supported — restart the app to force a refresh before TTL expiry, or set a shorter TTL in `config.yaml`.

---

### 4.3 Embedding Inference Optimization

**Problem:** Embedding model load time (~2–3s) and per-query encoding time (~14ms) impact first-request latency.

**Solution 1: Module-level singleton**
```python
# retriever.py — loaded once per process
_embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
_collection = _get_collection()  # ChromaDB client, also singleton
```

The model and ChromaDB client are initialized once at module import, not per request. Subsequent RAG calls reuse the loaded model.

**Solution 2: Pre-warm on startup**
`run.py` calls `python -m src.rag.ingest` (or checks the collection exists) before launching Streamlit. This forces the embedding model to load before the first user request.

**Measured impact:** First RAG query: ~1,200ms (model load + encode + query). Subsequent queries: ~15–30ms.

---

### 4.4 LLM Token Efficiency

**Router prompt design:** The router prompt is concise (~300 tokens) and requests a minimal JSON response (`{"agents": ["market", "planning"]}`). This keeps the router call fast and cheap — the router does not generate prose.

**Agent prompt structure:**
```
System: {agent-specific instructions} ({~200–400 tokens})
Context: {RAG chunks, if applicable} ({~600–800 tokens for top-5 chunks})
Context: {market data, if applicable} ({~300–500 tokens})
History: {last 3 message pairs} ({~200–600 tokens})
Human: {current query} ({~20–200 tokens})
```

**Conversation history truncation:** Only the last 3 human/AI message pairs are passed to agent prompts to bound context size. Full history is preserved in `state["messages"]` for UI display — truncation is only applied to the LLM prompt construction, not the state.

**Max tokens per agent response:** Set to 4096 in `config.yaml`. In practice, most agent responses are 300–800 tokens. The 4096 cap prevents runaway responses without cutting off normal answers.

---

### 4.5 Streamlit Rerender Optimization

**Problem:** Streamlit reruns the full script on every user interaction (button click, dropdown change, text input). If each rerender triggered LangGraph invocations or yFinance calls, the UI would be unusably slow.

**Solutions implemented:**

1. **LangGraph is only invoked on explicit form submit** (not on every rerender)
2. **Market data cache** prevents redundant API calls on period dropdown changes
3. **`st.session_state`** stores conversation history and chart data — charts are re-rendered from cached data, not re-fetched
4. **Plotly figures stored in session state** — period changes update the cached figure rather than re-fetching

---

### 4.6 Concurrency and Thread Safety

**LangGraph execution:** LangGraph's `StateGraph.invoke()` is synchronous. Streamlit runs each user session in a separate thread. Within a session, only one graph invocation runs at a time (tied to form submit).

**Shared mutable state risks:**
- `_cache` in `market_data.py`: Written and read across threads (different Streamlit sessions). The Python GIL provides basic safety for dict reads/writes, but there's a theoretical race window between TTL check and cache write. This is tolerable — the worst case is a redundant yFinance API call, not data corruption.
- ChromaDB client: The `PersistentClient` is process-level. ChromaDB's HNSW index is read-only during query; writes only happen during `ingest.py`, which runs as a separate process before the app starts. No concurrent write risk.

---

### 4.7 Scaling Limitations and Mitigation

This is a single-node application designed for educational use. Known limitations at scale:

| Limitation | Impact | Mitigation |
|---|---|---|
| In-memory market data cache | Lost on restart; not shared across workers | Acceptable for single-node; replace with Redis for multi-worker |
| ChromaDB local storage | Single-node, no replication | Replace with Qdrant/Pinecone for production deployment |
| Synchronous LLM calls | Each request blocks its thread | Streamlit is multi-threaded per session; parallel agents mitigate within-request latency |
| No request queuing | Concurrent users share yFinance rate limits | Add a rate limiter / request queue for >10 concurrent users |
| Streamlit full-rerun model | Unnecessary Python execution on every interaction | Use `st.cache_data` + `st.fragment` for compute-heavy components |

**Expected capacity:** 1–5 concurrent users with acceptable latency (<10s per query). Beyond 5 concurrent users, LLM API rate limits and yFinance request throttling become bottlenecks.

---

### 4.8 Memory Usage Profile

| Component | Memory | Notes |
|---|---|---|
| `all-MiniLM-L6-v2` model | ~130 MB | Loaded once per process |
| ChromaDB HNSW index | ~5–10 MB | 50 docs × ~7 chunks × 384 dims |
| Market data cache | ~1–5 MB | Dict of ~10–20 ticker entries |
| LangGraph state per request | ~50–200 KB | Message history + agent responses |
| Streamlit session state | ~1–10 MB per session | Includes Plotly figures |
| **Total (idle, 1 user)** | **~250–400 MB** | |
| **Total (active, 5 users)** | **~400–600 MB** | Session states additive |

The Docker image is sized accordingly — `requirements.txt` installs `torch` CPU-only (`--index-url https://download.pytorch.org/whl/cpu`) to avoid the 2+ GB GPU torch package.
