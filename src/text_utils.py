"""Text and category normalization utilities for complaint categorization."""

from __future__ import annotations

import math
import re
from typing import Optional

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
# Keep Latin letters, digits, Unicode Devanagari (\u0900-\u097F), and whitespace.
_ALLOWED_CHARS_RE = re.compile(r"[^a-z0-9\u0900-\u097F\s]", re.IGNORECASE)
_REPEATED_PUNCT_RE = re.compile(r"([^\w\s\u0900-\u097F])\1+")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_category(label: Optional[object]) -> str:
    """Trim leading/trailing whitespace and collapse internal multiple spaces."""
    if label is None or (isinstance(label, float) and math.isnan(label)):
        return ""
    return _WHITESPACE_RE.sub(" ", str(label).strip())


def normalize_complaint_text(text: Optional[object]) -> str:
    """Normalize complaint text while preserving Latin, digits, and Devanagari.

    Steps:
    1. Handle None/NaN safely.
    2. Lowercase.
    3. Remove URLs.
    4. Collapse excessive repeated punctuation.
    5. Strip characters outside Latin letters, digits, Devanagari (U+0900-U+097F),
       and whitespace.
    6. Collapse internal whitespace and trim edges.
    """
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return ""
    cleaned = str(text).lower()
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _REPEATED_PUNCT_RE.sub(r"\1", cleaned)
    cleaned = _ALLOWED_CHARS_RE.sub(" ", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def word_count(normalized_text: Optional[str]) -> int:
    """Return integer token count for normalized text."""
    if not normalized_text:
        return 0
    return len(normalized_text.split())
