"""Test fixture data for the AI Finance Assistant test suite."""
import json
from pathlib import Path

FIXTURES_DIR = Path(__file__).parent


def load_fixture(filename: str) -> dict:
    """Load a JSON fixture file by name (e.g. 'sample_queries.json')."""
    path = FIXTURES_DIR / filename
    with open(path) as f:
        return json.load(f)


def get_sample_queries() -> dict:
    return load_fixture("sample_queries.json")


def get_sample_market_data() -> dict:
    return load_fixture("sample_market_data.json")


def get_sample_portfolios() -> dict:
    return load_fixture("sample_portfolios.json")
