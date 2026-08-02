"""
Text cleaning and truncation helpers for the AI Content Intelligence Platform.

Used throughout the research pipeline to sanitise content from RSS feeds,
web scrapers, and APIs before it enters the LLM analysis stage.
"""

from __future__ import annotations

import html
import re


def clean_html(text: str) -> str:
    """
    Strip HTML tags and decode HTML entities from a string.

    Args:
        text: Raw HTML string.

    Returns:
        Plain text with tags removed and entities decoded.

    Example:
        clean_html("<p>Hello &amp; world</p>") → "Hello & world"
    """
    if not text:
        return ""
    # Decode HTML entities first
    text = html.unescape(text)
    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def truncate(text: str, max_length: int = 500, suffix: str = "…") -> str:
    """
    Truncate text to `max_length` characters, preserving word boundaries.

    Args:
        text: Input string.
        max_length: Maximum allowed length including suffix.
        suffix: String appended when truncation occurs.

    Returns:
        Original string if within limit, otherwise truncated string + suffix.
    """
    if not text or len(text) <= max_length:
        return text
    # Find last word boundary within the limit
    cut = text[: max_length - len(suffix)]
    word_boundary = cut.rsplit(" ", 1)
    truncated = word_boundary[0] if len(word_boundary) > 1 else cut
    return truncated + suffix


def slugify(text: str) -> str:
    """
    Convert text to a URL-friendly slug.

    Example:
        slugify("GPT-4o: A New Era?") → "gpt-4o-a-new-era"
    """
    text = text.lower()
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"[\s_-]+", "-", text)
    return text.strip("-")


def normalise_whitespace(text: str) -> str:
    """Collapse multiple whitespace characters (including newlines) into a single space."""
    return re.sub(r"\s+", " ", text).strip()


def extract_domain(url: str) -> str:
    """
    Extract the domain name from a URL.

    Example:
        extract_domain("https://arxiv.org/abs/2401.12345") → "arxiv.org"
    """
    match = re.search(r"https?://(?:www\.)?([^/?\s#]+)", url)
    return match.group(1) if match else url


def first_n_sentences(text: str, n: int = 3) -> str:
    """
    Return the first `n` sentences of a text string.

    Args:
        text: Input text.
        n: Number of sentences to extract.

    Returns:
        First n sentences joined together.
    """
    # Simple sentence splitter — sufficient for news summaries
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return " ".join(sentences[:n])
