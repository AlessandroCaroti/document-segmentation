from __future__ import annotations

from docseg.schema import Document
from docseg.segment.config import SegmentationConfig


def _span_tokens(document: Document, span: tuple[int, int]) -> int:
    start, end = span
    return sum(block.token_count for block in document.blocks[start:end])


def _is_single_heading(document: Document, span: tuple[int, int]) -> bool:
    return span[1] - span[0] == 1 and document.blocks[span[0]].kind == "heading"


def repair_spans(
    document: Document,
    spans: list[tuple[int, int]],
    config: SegmentationConfig,
) -> list[tuple[int, int]]:
    if not spans:
        return []

    repaired: list[tuple[int, int]] = []
    index = 0
    while index < len(spans):
        span = spans[index]
        index += 1

        while (
            (_span_tokens(document, span) < config.min_segment_tokens)
            or _is_single_heading(document, span)
        ) and index < len(spans):
            next_span = spans[index]
            span = (span[0], next_span[1])
            index += 1

        tokens = _span_tokens(document, span)
        if tokens < config.min_segment_tokens and repaired:
            previous = repaired.pop()
            repaired.append((previous[0], span[1]))
            continue
        repaired.append(span)

    return repaired
