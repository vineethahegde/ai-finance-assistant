# Performance Benchmarks

## What's Measured

| Suite | What's Benchmarked | External Deps |
|---|---|---|
| `rag` | ChromaDB query latency, embedding encode time, `retrieve_with_sources` overhead | None (local ChromaDB) |
| `market` | `resolve_ticker()` (ticker path vs company search path), `get_stock_data()` cold vs warm cache | Internet (yFinance) |
| `guardrails` | `validate_input()` for valid, blocked, and edge-case inputs | None |

> **Why no LLM benchmarks?** Claude API latency (~1–5s) is dominated by Anthropic server load, not our code. Use [LangSmith](https://smith.langchain.com) for per-node LLM latency tracing.

## Usage

```bash
# Prerequisites
python -m src.rag.ingest        # build ChromaDB index if not already done

# Run all suites (10 iterations each)
python benchmarks/run_benchmarks.py

# Run only RAG benchmarks (no internet required)
python benchmarks/run_benchmarks.py --suite rag

# Run only guardrail benchmarks
python benchmarks/run_benchmarks.py --suite guardrails

# Higher iteration count for tighter confidence intervals
python benchmarks/run_benchmarks.py --iterations 50

# Save results to JSON
python benchmarks/run_benchmarks.py --output benchmarks/results.json
```

## Baseline Results (Reference Machine: M2 MacBook Air, 16GB RAM)

| Benchmark | Median Latency |
|---|---|
| RAG retrieval — warm (ChromaDB query) | ~15 ms |
| RAG retrieval — cold (first call, model load) | ~1,200 ms |
| `resolve_ticker("AAPL")` — ticker fast path | ~50–150 ms |
| `resolve_ticker("Apple")` — company name search | ~200–500 ms |
| `get_stock_data("AAPL")` — cold (yFinance fetch) | ~400–800 ms |
| `get_stock_data("AAPL")` — warm (cache hit) | < 1 ms |
| `validate_input()` — valid query, no ticker | ~1 ms |
| `validate_input()` — valid query with ticker | ~50–200 ms |
| `validate_input()` — blocked query | < 1 ms |

## Reading the Output

```
✅  retrieve('What is dollar-cost averaging?...', category='education')
    mean=14.2ms  median=13.8ms  p95=18.1ms  min=12.1ms  max=22.3ms  (n=10, errors=0)
```

- **mean/median**: typical latency
- **p95**: worst-case latency for 95% of requests (use this for SLA planning)
- **errors**: count of exceptions during benchmark (investigate if > 0)
