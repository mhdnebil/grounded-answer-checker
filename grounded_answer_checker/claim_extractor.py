"""Rule-based extraction of sentence-sized claims from answer text."""

import re

from .models import Claim


_BULLET_PREFIX = re.compile(r"^\s*(?:[-*+] |\u2022\s+|\d+[.)]\s+)")
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n+")


def extract_claims(answer: str) -> tuple[Claim, ...]:
    """Split an answer into non-empty sentence or list-item claims.

    This lightweight splitter preserves punctuation and does not attempt to
    resolve references, combine related sentences, or understand discourse.
    """
    if not isinstance(answer, str):
        raise TypeError("answer must be a string.")
    if not answer.strip():
        raise ValueError("answer must not be empty.")

    chunks: list[str] = []
    for line in answer.splitlines():
        line = _BULLET_PREFIX.sub("", line).strip()
        if not line:
            continue
        chunks.extend(part.strip() for part in _SENTENCE_BOUNDARY.split(line) if part.strip())

    return tuple(Claim(text=text, index=index) for index, text in enumerate(chunks))
