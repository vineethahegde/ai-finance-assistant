"""
Quick API key validation script.
Run from the project root:  python test_keys.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Load .env before anything else
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env")


def _ok(msg: str) -> None:
    print(f"  \033[92m✓\033[0m  {msg}")


def _fail(msg: str) -> None:
    print(f"  \033[91m✗\033[0m  {msg}")


def _section(title: str) -> None:
    print(f"\n{'─' * 50}")
    print(f"  {title}")
    print(f"{'─' * 50}")


# ──────────────────────────────────────────────────────────────
# 1. Anthropic / Claude
# ──────────────────────────────────────────────────────────────
def test_anthropic() -> bool:
    _section("Anthropic API Key (Claude Sonnet)")
    key = os.getenv("ANTHROPIC_API_KEY", "")
    if not key:
        _fail("ANTHROPIC_API_KEY is not set in .env")
        return False
    _ok(f"Key found: {key[:12]}...{key[-4:]}")

    try:
        from anthropic import Anthropic
        client = Anthropic(api_key=key)
        response = client.messages.create(
            model="claude-sonnet-4-5",
            max_tokens=32,
            messages=[{"role": "user", "content": "Reply with exactly: API_OK"}],
        )
        reply = response.content[0].text.strip()
        _ok(f"Claude responded: '{reply}'")
        _ok(f"Input tokens used: {response.usage.input_tokens}")
        _ok(f"Output tokens used: {response.usage.output_tokens}")
        return True
    except Exception as exc:
        _fail(f"Anthropic call failed: {exc}")
        return False


# ──────────────────────────────────────────────────────────────
# 2. LangSmith
# ──────────────────────────────────────────────────────────────
def test_langsmith() -> bool:
    _section("LangSmith API Key (Tracing)")
    key = os.getenv("LANGCHAIN_API_KEY", "")
    project = os.getenv("LANGCHAIN_PROJECT", "ai-finance-assistant")

    if not key:
        _fail("LANGCHAIN_API_KEY is not set in .env")
        return False
    _ok(f"Key found: {key[:12]}...{key[-4:]}")
    _ok(f"Project: {project}")

    try:
        from langsmith import Client
        client = Client(api_key=key)
        # List projects to verify auth works
        projects = list(client.list_projects())
        _ok(f"LangSmith auth succeeded — {len(projects)} project(s) found")
        project_names = [p.name for p in projects[:5]]
        if project_names:
            _ok(f"Projects: {', '.join(project_names)}")
        return True
    except Exception as exc:
        _fail(f"LangSmith call failed: {exc}")
        return False


# ──────────────────────────────────────────────────────────────
# 3. yFinance (no API key — just connectivity)
# ──────────────────────────────────────────────────────────────
def test_yfinance() -> bool:
    _section("yFinance (Market Data — no API key required)")
    try:
        import yfinance as yf
        ticker = yf.Ticker("AAPL")
        price = ticker.fast_info.last_price
        if price:
            _ok(f"AAPL last price: ${price:,.2f}")
        else:
            _fail("Got a response but price was None — possible rate limit")
            return False

        # Test company name search
        results = yf.Search("Microsoft", max_results=1).quotes
        if results:
            symbol = results[0].get("symbol", "?")
            _ok(f"Company name search: 'Microsoft' → {symbol}")
        else:
            _fail("Company name search returned no results")
            return False

        return True
    except Exception as exc:
        _fail(f"yFinance failed: {exc}")
        return False


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────
def main() -> None:
    print("\n" + "=" * 50)
    print("  AI Finance Assistant — API Key Test")
    print("=" * 50)

    results = {
        "Anthropic (Claude)": test_anthropic(),
        "LangSmith (Tracing)": test_langsmith(),
        "yFinance (Market Data)": test_yfinance(),
    }

    _section("Summary")
    all_pass = True
    for name, passed in results.items():
        if passed:
            _ok(name)
        else:
            _fail(name)
            all_pass = False

    print()
    if all_pass:
        print("  \033[92mAll checks passed — you're ready to run the app!\033[0m")
        print("  Run:  streamlit run src/web_app/app.py")
    else:
        print("  \033[91mSome checks failed — fix the issues above before running the app.\033[0m")
    print()
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
