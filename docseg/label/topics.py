from __future__ import annotations

import re
from collections import Counter

from docseg.schema import Segment

_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "of",
    "on",
    "or",
    "the",
    "to",
    "with",
}


def keywords_for_text(text: str, limit: int = 3) -> list[str]:
    tokens = [
        token.lower()
        for token in re.findall(r"\b\w{3,}\b", text, flags=re.UNICODE)
        if token.lower() not in _STOPWORDS
    ]
    counts = Counter(tokens)
    return [word for word, _ in counts.most_common(limit)]


def assign_labels(segments: list[Segment]) -> None:
    for segment in segments:
        keywords = keywords_for_text(segment.text)
        segment.topic_id = None
        segment.topic_keywords = keywords
        segment.topic_label = " ".join(keywords[:2]) if keywords else None
