"""
utils.py
--------
Small shared helpers: formatting, label prettification, and simple
overlap/text utilities used across the app and evaluation scripts.
"""

from typing import Iterable


def prettify(tag: str) -> str:
    """Convert an internal snake_case tag into a display-friendly label."""
    return tag.replace("_", " ").title()


def format_percent(x: float) -> str:
    return f"{x * 100:.0f}%"


def truncate_list(items: Iterable[str], limit: int = 3) -> str:
    items = list(items)
    if len(items) <= limit:
        return ", ".join(prettify(i) for i in items)
    shown = ", ".join(prettify(i) for i in items[:limit])
    return f"{shown} +{len(items) - limit} more"


def score_band(score: float) -> str:
    """Map a 0-100 suitability score to a qualitative band for display."""
    if score >= 75:
        return "Strong Fit"
    if score >= 50:
        return "Moderate Fit"
    return "Weak Fit"
