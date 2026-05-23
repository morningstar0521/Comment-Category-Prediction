"""
preprocessing.py — Text cleaning utilities for comment classification.

Two complementary strategies provide different views of the same text:
  - Standard: preserves useful punctuation signals for sentiment/toxicity detection
  - Aggressive: alpha-only, optimal for character n-gram models
"""

import re


def clean_standard(text: str) -> str:
    """Standard cleaning: lowercase, normalise URLs, collapse repeated chars.

    Preserves punctuation (!?.) which carries signal for sentiment analysis.
    Used by models 1-4 and tree-based models.
    """
    t = str(text).lower()
    t = re.sub(r"http\S+|www\S+", " url ", t)
    t = re.sub(r'(.)\1{3,}', r'\1\1', t)
    t = re.sub(r"[^a-z0-9!?.,;:'\s]", " ", t)
    return re.sub(r'\s+', ' ', t).strip()


def clean_minimal(text: str) -> str:
    """Minimal cleaning: lowercase and URL removal only.

    Keeps the most raw representation — useful for n-gram models that
    benefit from seeing punctuation patterns and mixed-case words.
    """
    t = str(text).lower()
    t = re.sub(r"http\S+|www\S+", " url ", t)
    return re.sub(r'\s+', ' ', t).strip()


def clean_aggressive(text: str) -> str:
    """Aggressive cleaning: alpha-only, removes all digits and punctuation.

    Produces a 'pure word' view — particularly useful as a complementary
    TF-IDF representation that captures different lexical patterns than
    the standard clean text.
    """
    t = str(text).lower()
    t = re.sub(r"http\S+|www\S+", " ", t)
    t = re.sub(r'[^a-z\s]', ' ', t)
    return re.sub(r'\s+', ' ', t).strip()
