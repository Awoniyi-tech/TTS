"""
ỌRỌ̀ — Text Processing Utilities

Handles text normalization for marketplace conversations:
- Number/currency normalization (₦5000 → "five thousand naira")
- Yoruba-specific text cleaning
- Code-switch detection heuristics
"""

import re
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# Common Yoruba market terms and their normalized forms
MARKET_TERMS = {
    "congo": "congo",  # A unit of measurement for grains
    "mudu": "mudu",    # Another unit of measurement
    "derica": "derica",  # Tin-based measurement
    "oloshi": "oloshi",  # Common exclamation
    "oga": "oga",      # Boss/sir
    "madam": "madam",  # Ma'am
    "abeg": "abeg",    # Please (Pidgin)
    "wetin": "wetin",  # What (Pidgin)
    "how much": "how much",
    "elo ni": "elo ni",  # How much (Yoruba)
    "ẹlòó ni": "ẹlòó ni",  # How much (Yoruba, diacritized)
}

# Nigerian currency patterns
NAIRA_PATTERN = re.compile(r"[₦#]?\s*(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)")

# Yoruba diacritic characters (used for language detection heuristic)
YORUBA_DIACRITICS = set("àáèéìíòóùúẹọṣÀÁÈÉÌÍÒÓÙÚẸỌṢ")


def normalize_text(text: str) -> str:
    """
    Basic text normalization for pipeline input.

    - Strips excess whitespace
    - Normalizes unicode
    - Preserves diacritics (critical for Yoruba)
    """
    import unicodedata

    # Normalize unicode (NFC preserves composed diacritics)
    text = unicodedata.normalize("NFC", text)

    # Collapse multiple spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


def normalize_numbers(text: str) -> str:
    """
    Normalize Nigerian currency references in text.

    Examples:
        "₦5000" → "five thousand naira"
        "5,000 naira" → "five thousand naira"
    """
    # Simple number-to-word conversion for common market amounts
    number_words = {
        "100": "one hundred",
        "200": "two hundred",
        "500": "five hundred",
        "1000": "one thousand",
        "1500": "one thousand five hundred",
        "2000": "two thousand",
        "2500": "two thousand five hundred",
        "3000": "three thousand",
        "5000": "five thousand",
        "10000": "ten thousand",
        "15000": "fifteen thousand",
        "20000": "twenty thousand",
        "50000": "fifty thousand",
    }

    def replace_naira(match):
        amount = match.group(1).replace(",", "")
        word = number_words.get(amount, amount)
        return f"{word} naira"

    # Replace ₦ or # prefixed numbers
    result = re.sub(r"[₦#]\s*(\d{1,3}(?:,\d{3})*)", replace_naira, text)
    return result


def has_yoruba_diacritics(text: str) -> bool:
    """Check if text contains Yoruba-specific diacritic characters."""
    return bool(set(text) & YORUBA_DIACRITICS)


def detect_code_switching(text: str) -> dict:
    """
    Simple heuristic to detect Yoruba-English code-switching.

    Returns a dict with:
        - has_code_switch: bool
        - yoruba_ratio: float (0-1)
        - english_ratio: float (0-1)
    """
    words = text.lower().split()
    if not words:
        return {"has_code_switch": False, "yoruba_ratio": 0, "english_ratio": 0}

    # Common Yoruba words (undiacritized forms too)
    yoruba_markers = {
        "ni", "mi", "wa", "se", "ko", "si", "mo", "ti", "je", "lo",
        "elo", "ewo", "owo", "oja", "fun", "ra", "ta", "pelu", "ati",
        "ẹlòó", "ṣé", "kò", "sí", "jẹ́", "wà", "rà", "tà",
        "bawo", "nibo", "kilode", "ese", "omo", "baba", "iya",
    }

    # Common Pidgin/English markers
    english_markers = {
        "the", "is", "a", "how", "much", "please", "thank", "you",
        "want", "buy", "sell", "price", "give", "me", "this", "that",
        "abeg", "wetin", "dey", "na", "for", "no", "yes",
    }

    yor_count = sum(1 for w in words if w in yoruba_markers)
    eng_count = sum(1 for w in words if w in english_markers)
    total = len(words)

    yor_ratio = yor_count / total
    eng_ratio = eng_count / total

    return {
        "has_code_switch": yor_ratio > 0.1 and eng_ratio > 0.1,
        "yoruba_ratio": round(yor_ratio, 2),
        "english_ratio": round(eng_ratio, 2),
    }


def clean_translation_output(text: str) -> str:
    """
    Clean up LLM translation output.

    Removes common artifacts like quotes, prefixes, trailing explanations.
    """
    # Remove surrounding quotes
    text = text.strip().strip('"').strip("'")

    # Remove common LLM prefixes
    prefixes_to_remove = [
        "Translation:",
        "Here is the translation:",
        "The translation is:",
        "Translated text:",
    ]
    for prefix in prefixes_to_remove:
        if text.lower().startswith(prefix.lower()):
            text = text[len(prefix):].strip()

    # Remove trailing explanations (after period + newline)
    if "\n" in text:
        text = text.split("\n")[0].strip()

    return text
