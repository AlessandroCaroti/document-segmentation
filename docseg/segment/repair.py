from __future__ import annotations

from docseg.schema import Document
from docseg.segment.config import SegmentationConfig


def _span_tokens(document: Document, span: tuple[int, int]) -> int:
    start, end = span
    return sum(block.token_count for block in document.blocks[start:end])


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
        tokens = _span_tokens(document, span)
        single_heading = (
            span[1] - span[0] == 1
            and document.blocks[span[0]].kind == "heading"
        )
        if (tokens < config.min_segment_tokens or single_heading) and index + 1 < len(spans):
            next_span = spans[index + 1]
            repaired.append((span[0], next_span[1]))
            index += 2
            continue
        if tokens < config.min_segment_tokens and repaired:
            previous = repaired.pop()
            repaired.append((previous[0], span[1]))
            index += 1
            continue
        repaired.append(span)
        index += 1

    return repaired
