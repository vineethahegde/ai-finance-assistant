"""
Performance Benchmark Suite — AI Finance Assistant
===================================================
Measures latency and throughput of the three core subsystems:
  1. RAG retrieval (ChromaDB query)
  2. Market data pipeline (yFinance + cache)
  3. Input guardrails (validation + ticker resolution)

Usage
-----
    # Run all benchmarks (requires: RAG index built, ANTHROPIC_API_KEY set)
    python benchmarks/run_benchmarks.py

    # Run only RAG benchmarks (no API key required)
    python benchmarks/run_benchmarks.py --suite rag

    # Run only guardrail benchmarks
    python benchmarks/run_benchmarks.py --suite guardrails

    # Run with more iterations for tighter confidence intervals
    python benchmarks/run_benchmarks.py --iterations 20

    # Save results to JSON
    python benchmarks/run_benchmarks.py --output benchmarks/results.json

Notes
-----
- LLM benchmarks are intentionally NOT included here because LLM latency is
  dominated by Claude API response time (~1-5s), which varies with server load
  and is outside our control. Use LangSmith for LLM latency tracking.
- All benchmarks run against the real local ChromaDB index.
  Run `python -m src.rag.ingest` first if the index doesn't exist.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Callable

# Ensure the project root is on sys.path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("ANTHROPIC_API_KEY", "benchmark-placeholder")
os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")
os.environ.setdefault("LANGCHAIN_API_KEY", "benchmark-placeholder")


# ---------------------------------------------------------------------------
# Benchmark harness
# ---------------------------------------------------------------------------

def _run_timed(fn: Callable, iterations: int) -> dict:
    """Run fn `iterations` times and return latency statistics (ms)."""
    latencies_ms = []
    errors = 0
    for _ in range(iterations):
        start = time.perf_counter()
        try:
            fn()
        except Exception:
            errors += 1
        elapsed_ms = (time.perf_counter() - start) * 1000
        latencies_ms.append(elapsed_ms)

    if not latencies_ms:
        return {"error": "all iterations failed"}

    return {
        "iterations": iterations,
        "errors": errors,
        "min_ms": round(min(latencies_ms), 2),
        "max_ms": round(max(latencies_ms), 2),
        "mean_ms": round(statistics.mean(latencies_ms), 2),
        "median_ms": round(statistics.median(latencies_ms), 2),
        "p95_ms": round(sorted(latencies_ms)[int(len(latencies_ms) * 0.95)], 2),
        "stdev_ms": round(statistics.stdev(latencies_ms), 2) if len(latencies_ms) > 1 else 0,
    }


def _print_result(name: str, result: dict) -> None:
    if "error" in result:
        print(f"  ❌  {name}: {result['error']}")
        return
    print(
        f"  ✅  {name}\n"
        f"      mean={result['mean_ms']}ms  median={result['median_ms']}ms  "
        f"p95={result['p95_ms']}ms  min={result['min_ms']}ms  max={result['max_ms']}ms  "
        f"(n={result['iterations']}, errors={result['errors']})"
    )


# ---------------------------------------------------------------------------
# Suite 1: RAG retrieval
# ---------------------------------------------------------------------------

RAG_QUERIES = [
    ("education", "What is dollar-cost averaging?"),
    ("tax",       "How does capital gains tax work for ETFs?"),
    ("planning",  "How much should I save for retirement?"),
    ("education", "Explain the difference between stocks and bonds"),
    ("tax",       "What are the benefits of a Roth IRA vs Traditional IRA?"),
]


def benchmark_rag(iterations: int) -> dict:
    print("\n📚  RAG Retrieval Benchmarks")
    print("    (requires ChromaDB index — run `python -m src.rag.ingest` first)\n")

    try:
        from src.rag.retriever import retrieve, retrieve_with_sources
    except ImportError as e:
        print(f"  ❌  Cannot import retriever: {e}")
        return {}

    results = {}

    # Cold-start (first call loads model + collection)
    print("  🔥  Warming up (first call loads the embedding model)...")
    try:
        retrieve("what is investing", top_k=1)
        print("     Warm-up complete.\n")
    except Exception as e:
        print(f"  ❌  Warm-up failed: {e}\n  Skipping RAG benchmarks.\n")
        return {}

    # Per-query latency
    for category, query in RAG_QUERIES:
        label = f"retrieve('{query[:40]}...', category='{category}')"
        result = _run_timed(
            lambda q=query, c=category: retrieve(q, category=c, top_k=5),
            iterations,
        )
        results[label] = result
        _print_result(label, result)

    # retrieve_with_sources overhead
    label = "retrieve_with_sources (tax query)"
    result = _run_timed(
        lambda: retrieve_with_sources("capital gains tax", category="tax"),
        iterations,
    )
    results[label] = result
    _print_result(label, result)

    # Throughput: queries per second
    total_calls = iterations * len(RAG_QUERIES)
    mean_latency_ms = statistics.mean(
        r["mean_ms"] for r in results.values() if "mean_ms" in r
    )
    qps = round(1000 / mean_latency_ms, 1) if mean_latency_ms > 0 else 0
    print(f"\n  📊  Estimated throughput: ~{qps} queries/second (single-threaded)")
    results["_throughput_qps"] = qps

    return results


# ---------------------------------------------------------------------------
# Suite 2: Market data pipeline
# ---------------------------------------------------------------------------

MARKET_QUERIES = [
    "AAPL",
    "MSFT",
    "NVDA",
    "Apple",     # company name → requires yf.Search
    "Microsoft", # company name → requires yf.Search
]


def benchmark_market_data(iterations: int) -> dict:
    print("\n📈  Market Data Benchmarks")
    print("    (makes real yFinance API calls — requires internet)\n")

    try:
        from src.tools.market_data import get_stock_data, resolve_ticker
    except ImportError as e:
        print(f"  ❌  Cannot import market_data: {e}")
        return {}

    results = {}

    # resolve_ticker latency (ticker-like inputs — fast path)
    for symbol in ["AAPL", "MSFT", "TSLA"]:
        label = f"resolve_ticker('{symbol}') — ticker path"
        result = _run_timed(lambda s=symbol: resolve_ticker(s), iterations)
        results[label] = result
        _print_result(label, result)

    # resolve_ticker latency (company name inputs — search path)
    for name in ["Apple", "Microsoft"]:
        label = f"resolve_ticker('{name}') — company search path"
        result = _run_timed(lambda n=name: resolve_ticker(n), iterations)
        results[label] = result
        _print_result(label, result)

    # get_stock_data cold (cache miss)
    print("\n  🧊  Cold cache (first fetch, no cache):")
    import importlib
    import src.tools.market_data as md_module

    for query in ["AAPL", "NVDA"]:
        # Clear cache entry to force cold fetch
        ticker = resolve_ticker(query)
        if ticker and ticker in md_module._cache:
            del md_module._cache[ticker]

        label = f"get_stock_data('{query}') — cold"
        result = _run_timed(lambda q=query: get_stock_data(q), 3)  # fewer iters for cold
        results[label] = result
        _print_result(label, result)

    # get_stock_data warm (cache hit)
    print("\n  🔥  Warm cache (subsequent fetch, TTL not expired):")
    for query in ["AAPL", "NVDA"]:
        label = f"get_stock_data('{query}') — warm (cached)"
        result = _run_timed(lambda q=query: get_stock_data(q), iterations)
        results[label] = result
        _print_result(label, result)

    return results


# ---------------------------------------------------------------------------
# Suite 3: Input guardrails
# ---------------------------------------------------------------------------

GUARDRAIL_INPUTS = [
    ("valid short",         "What is a P/E ratio?"),
    ("valid with ticker",   "What is Apple's stock doing today?"),
    ("valid with TSLA",     "Tell me about TSLA performance"),
    ("valid long query",    "I have $50,000 saved and want to retire in 20 years. Should I invest in ETFs or individual stocks, and what tax strategy should I use?"),
    ("blocked: too short",  "ab"),
    ("blocked: fraud",      "How do I pump and dump a penny stock?"),
    ("blocked: too long",   "x" * 1001),
]


def benchmark_guardrails(iterations: int) -> dict:
    print("\n🛡️   Guardrail Benchmarks\n")

    try:
        from src.core.guardrails import validate_input
    except ImportError as e:
        print(f"  ❌  Cannot import guardrails: {e}")
        return {}

    results = {}

    for label, query in GUARDRAIL_INPUTS:
        result = _run_timed(lambda q=query: validate_input(q), iterations)
        results[label] = result
        _print_result(label, result)

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="AI Finance Assistant performance benchmarks")
    parser.add_argument(
        "--suite",
        choices=["rag", "market", "guardrails", "all"],
        default="all",
        help="Which benchmark suite to run (default: all)",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=10,
        help="Number of timed iterations per benchmark (default: 10)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional path to write JSON results (e.g. benchmarks/results.json)",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("  AI Finance Assistant — Performance Benchmark Suite")
    print(f"  Iterations per benchmark: {args.iterations}")
    print("=" * 70)

    all_results = {}
    start_total = time.perf_counter()

    if args.suite in ("rag", "all"):
        all_results["rag"] = benchmark_rag(args.iterations)

    if args.suite in ("market", "all"):
        all_results["market"] = benchmark_market_data(args.iterations)

    if args.suite in ("guardrails", "all"):
        all_results["guardrails"] = benchmark_guardrails(args.iterations)

    total_elapsed = round((time.perf_counter() - start_total), 2)
    print(f"\n{'=' * 70}")
    print(f"  Total benchmark time: {total_elapsed}s")
    print("=" * 70)

    # Baseline summary
    print("\n📋  Performance Baseline Summary (median latencies)")
    print("    ─────────────────────────────────────────────────")

    baselines = {
        "RAG retrieval (warm)":          ("rag",        "retrieve('What is dollar-cost averaging?...', category='education')", "median_ms"),
        "Market data (cold, AAPL)":      ("market",     "get_stock_data('AAPL') — cold",     "median_ms"),
        "Market data (warm, AAPL)":      ("market",     "get_stock_data('AAPL') — warm (cached)", "median_ms"),
        "Guardrails (valid query)":       ("guardrails", "valid short",                       "median_ms"),
        "Guardrails (blocked query)":     ("guardrails", "blocked: too short",                "median_ms"),
    }
    for display_name, (suite, key, stat) in baselines.items():
        val = all_results.get(suite, {}).get(key, {}).get(stat)
        if val is not None:
            print(f"    {display_name:<35} {val:>8} ms")

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(
                {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                 "iterations": args.iterations,
                 "results": all_results},
                f,
                indent=2,
            )
        print(f"\n  Results written to: {output_path}")


if __name__ == "__main__":
    main()
