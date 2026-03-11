"""
preprocess.py
-------------
Cleans and normalizes raw extracted PDF text before sending
it to the LLM classifier.

Steps:
  1. Convert to lowercase
  2. Remove special/non-ASCII characters
  3. Collapse extra whitespace
  4. Truncate to first 3000 characters
"""

import re


# Maximum number of characters to send to the LLM
MAX_TEXT_LENGTH = 3000


def clean_text(raw_text: str) -> str:
    """
    Clean and normalize raw PDF text for LLM classification.

    Args:
        raw_text (str): Raw text extracted from a PDF.

    Returns:
        str: Cleaned, truncated text string.
    """
    if not raw_text or not raw_text.strip():
        return ""

    # Step 1: Lowercase
    text = raw_text.lower()

    # Step 2: Remove non-ASCII and special characters (keep alphanumerics, spaces, basic punctuation)
    text = re.sub(r"[^a-z0-9\s.,:\-/()]", " ", text)

    # Step 3: Collapse multiple spaces/newlines into a single space
    text = re.sub(r"\s+", " ", text)

    # Step 4: Strip leading/trailing whitespace
    text = text.strip()

    # Step 5: Truncate to first MAX_TEXT_LENGTH characters
    if len(text) > MAX_TEXT_LENGTH:
        text = text[:MAX_TEXT_LENGTH]

    return text
