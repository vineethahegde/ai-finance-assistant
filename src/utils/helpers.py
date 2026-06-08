"""Shared utility helpers."""
from __future__ import annotations

import logging
import re
from typing import Any

from src.core.config import get_settings

settings = get_settings()

logging.basicConfig(
    level=getattr(logging, settings.log_level, logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def is_likely_ticker(text: str) -> bool:
    """Return True if the token looks like a stock ticker (1-5 uppercase letters)."""
    cleaned = text.strip().upper()
    return bool(re.fullmatch(r"[A-Z]{1,5}(\.[A-Z]{1,2})?", cleaned))


def format_currency(value: float) -> str:
    """Format a float as USD currency string."""
    return f"${value:,.2f}"


def format_percent(value: float) -> str:
    """Format a float as percentage string."""
    return f"{value:.2f}%"


def truncate(text: str, max_len: int = 300) -> str:
    """Truncate text with an ellipsis if it exceeds max_len."""
    return text if len(text) <= max_len else text[: max_len - 3] + "..."


def safe_get(d: dict, *keys: str, default: Any = None) -> Any:
    """Safely traverse nested dicts."""
    for key in keys:
        if not isinstance(d, dict):
            return default
        d = d.get(key, default)  # type: ignore[assignment]
    return d
