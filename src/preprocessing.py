"""Consistent text preprocessing for training and live prediction."""

from __future__ import annotations

import re
from typing import Iterable

from nltk.tokenize import wordpunct_tokenize


URL_PATTERN = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
PHONE_PATTERN = re.compile(
    r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)"
)
LONG_NUMBER_PATTERN = re.compile(r"(?<!\w)\d{4,}(?!\w)")
SHORT_NUMBER_PATTERN = re.compile(r"(?<!\w)\d+(?!\w)")
WHITESPACE_PATTERN = re.compile(r"\s+")
PUNCTUATION_PATTERN = re.compile(r"[^\w\s$€£¥₹]")

DEFAULT_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "for",
    "from", "in", "is", "it", "of", "on", "or", "that", "the", "to",
    "was", "were", "with", "you", "your",
}


def validate_text(text: object) -> str:
    """Validate that text is a string and return it unchanged."""
    if not isinstance(text, str):
        raise TypeError("Text must be a string.")
    if not text.strip():
        raise ValueError("Text cannot be empty or whitespace-only.")
    return text


def normalize_text(text: str) -> str:
    """Normalize Unicode punctuation and whitespace without removing signals."""
    validate_text(text)
    normalized = text.replace("\u2018", "'").replace("\u2019", "'")
    normalized = normalized.replace("\u201c", '"').replace("\u201d", '"')
    normalized = normalized.replace("\u2013", "-").replace("\u2014", "-")
    normalized = normalized.replace("\u00a0", " ")
    return normalized


def lowercase_text(text: str) -> str:
    """Convert text to lowercase."""
    return normalize_text(text).lower()


def clean_whitespace(text: str) -> str:
    """Collapse all whitespace to a single space and strip boundaries."""
    if not isinstance(text, str):
        raise TypeError("Text must be a string.")
    if not text.strip():
        return ""
    return WHITESPACE_PATTERN.sub(" ", normalize_text(text)).strip()


def handle_urls(text: str) -> str:
    """Replace URLs with a stable URL signal marker."""
    return URL_PATTERN.sub(" url_token ", normalize_text(text))


def handle_email_addresses(text: str) -> str:
    """Replace email addresses with a stable email signal marker."""
    return EMAIL_PATTERN.sub(" email_token ", normalize_text(text))


def handle_numerical_patterns(text: str) -> str:
    """Replace phone numbers and numbers with stable signal markers."""
    text = PHONE_PATTERN.sub(" phone_token ", normalize_text(text))
    text = LONG_NUMBER_PATTERN.sub(" number_token ", text)
    text = SHORT_NUMBER_PATTERN.sub(" number_token ", text)
    return text


def handle_punctuation(text: str) -> str:
    """Remove punctuation while retaining currency symbols and word boundaries."""
    text = normalize_text(text)
    text = PUNCTUATION_PATTERN.sub(" ", text)
    return clean_whitespace(text)


def tokenize_text(text: str) -> list[str]:
    """Tokenise text using NLTK word punctuation tokenisation."""
    return wordpunct_tokenize(clean_whitespace(text))


def remove_stopwords(
    tokens: Iterable[str],
    stopwords: Iterable[str] | None = None,
) -> list[str]:
    """Remove stopwords from tokens while preserving promotional signals."""
    selected = set(stopwords) if stopwords is not None else DEFAULT_STOPWORDS
    return [token for token in tokens if token.lower() not in selected]


def preprocess_text(
    text: str,
    *,
    remove_stop_words: bool = False,
    stopwords: Iterable[str] | None = None,
) -> str:
    """Run the complete preprocessing pipeline used by training and prediction."""
    text = validate_text(text)
    text = normalize_text(text)
    text = lowercase_text(text)
    text = handle_urls(text)
    text = handle_email_addresses(text)
    text = handle_numerical_patterns(text)
    text = handle_punctuation(text)
    tokens = tokenize_text(text)
    if remove_stop_words:
        tokens = remove_stopwords(tokens, stopwords)
    return clean_whitespace(" ".join(tokens))

