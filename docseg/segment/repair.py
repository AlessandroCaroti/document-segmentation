from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from docseg.schema import BoundaryDebug, Document
from docseg.segment.config import SegmentationConfig
from docseg.segment.features import BoundaryCandidate, build_candidates, cosine_similarity


def _span_tokens(document: Document, span: tuple[int, int]) -> int:
    start, end = span
    return sum(block.token_count for block in document.blocks[start:end])


def _is_single_heading(document: Document, span: tuple[int, int]) -> bool:
    return span[1] - span[0] == 1 and document.blocks[span[0]].kind == "heading"


@dataclass(slots=True)
class RepairResult:
    spans: list[tuple[int, int]]
    boundary_debug: dict[int, BoundaryDebug]
    warnings: list[dict[str, object]]


def _normalize_boundary_debug(
    boundary_debug: dict[int | str, BoundaryDebug | dict[str, Any]] | None,
) -> dict[int, BoundaryDebug]:
    normalized: dict[int, BoundaryDebug] = {}
    for raw_gap, raw_debug in (boundary_debug or {}).items():
        gap = int(raw_gap)
        if isinstance(raw_debug, BoundaryDebug):
            normalized[gap] = raw_debug
            continue
        normalized[gap] = BoundaryDebug(
            confidence=float(raw_debug.get("confidence", 0.0)),
            reasons=list(raw_debug.get("reasons", [])),
            score_components=dict(raw_debug.get("score_components", {})),
        )
    return normalized


def _span_embedding(
    block_embeddings: np.ndarray,
    span: tuple[int, int],
) -> np.ndarray:
    start, end = span
    return block_embeddings[start:end].mean(axis=0)


def _span_similarity(
    block_embeddings: np.ndarray,
    left: tuple[int, int],
    right: tuple[int, int],
) -> float:
    return cosine_similarity(
        _span_embedding(block_embeddings, left),
        _span_embedding(block_embeddings, right),
    )


def _choose_merge_direction(
    spans: list[tuple[int, int]],
    index: int,
    block_embeddings: np.ndarray | None,
) -> str | None:
    has_previous = index > 0
    has_next = index + 1 < len(spans)
    if has_previous and has_next and block_embeddings is not None:
        previous_similarity = _span_similarity(
            block_embeddings,
            spans[index - 1],
            spans[index],
        )
        next_similarity = _span_similarity(
            block_embeddings,
            spans[index],
            spans[index + 1],
        )
        return "previous" if previous_similarity >= next_similarity else "next"
    if has_next:
        return "next"
    if has_previous:
        return "previous"
    return None


def _merge_tiny_spans(
    document: Document,
    spans: list[tuple[int, int]],
    config: SegmentationConfig,
    block_embeddings: np.ndarray | None,
    boundary_debug: dict[int, BoundaryDebug],
) -> list[tuple[int, int]]:
    repaired = list(spans)
    changed = True
    while changed:
        changed = False
        for index, span in enumerate(repaired):
            if (
                _span_tokens(document, span) >= config.min_segment_tokens
                and not _is_single_heading(document, span)
            ):
                continue

            direction = _choose_merge_direction(
                repaired,
                index,
                block_embeddings,
            )
            if direction == "previous":
                previous = repaired[index - 1]
                boundary_debug.pop(span[0], None)
                repaired[index - 1 : index + 1] = [(previous[0], span[1])]
                changed = True
                break
            if direction == "next":
                next_span = repaired[index + 1]
                boundary_debug.pop(next_span[0], None)
                repaired[index : index + 2] = [(span[0], next_span[1])]
                changed = True
                break
        if len(repaired) <= 1:
            break
    return repaired


def _window_blocks(span: tuple[int, int], config: SegmentationConfig) -> int:
    if config.fine_window_blocks is not None:
        return config.fine_window_blocks
    return max(1, min(5, (span[1] - span[0]) // 4 or 1))


def _balanced_split(
    document: Document,
    start: int,
    gap_index: int,
    end: int,
    config: SegmentationConfig,
) -> bool:
    return (
        _span_tokens(document, (start, gap_index)) >= config.min_segment_tokens
        and _span_tokens(document, (gap_index, end)) >= config.min_segment_tokens
    )


def _size_split_candidate(
    document: Document,
    span: tuple[int, int],
    config: SegmentationConfig,
) -> int | None:
    start, end = span
    eligible = [
        gap_index
        for gap_index in range(start + 1, end)
        if _balanced_split(document, start, gap_index, end, config)
    ]
    if not eligible:
        return None
    midpoint = _span_tokens(document, span) / 2.0
    return min(
        eligible,
        key=lambda gap_index: abs(
            _span_tokens(document, (start, gap_index)) - midpoint
        ),
    )


def _candidate_debug(candidate: BoundaryCandidate) -> BoundaryDebug:
    reasons = list(candidate.reasons)
    if "repair_split_oversized" not in reasons:
        reasons.append("repair_split_oversized")
    return BoundaryDebug(
        confidence=max(0.0, min(1.0, candidate.score)),
        reasons=reasons,
        score_components={
            "semantic_valley_depth": candidate.semantic_valley_depth,
            "coherence_gain": candidate.coherence_gain,
            "structural_prior": candidate.structural_prior,
            "size_prior": candidate.size_prior,
            "orphan_penalty": candidate.orphan_penalty,
            "extraction_noise_penalty": candidate.extraction_noise_penalty,
        },
    )


def _fallback_debug(document: Document, span: tuple[int, int], gap_index: int) -> BoundaryDebug:
    left_tokens = _span_tokens(document, (span[0], gap_index))
    right_tokens = _span_tokens(document, (gap_index, span[1]))
    total_tokens = max(1, left_tokens + right_tokens)
    balance = 1.0 - abs(left_tokens - right_tokens) / total_tokens
    return BoundaryDebug(
        confidence=max(0.0, min(1.0, balance)),
        reasons=["repair_split_oversized", "target_size"],
        score_components={"size_prior": balance},
    )


def _split_candidate(
    document: Document,
    span: tuple[int, int],
    config: SegmentationConfig,
    block_embeddings: np.ndarray | None,
) -> tuple[int, BoundaryDebug] | None:
    start, end = span
    if block_embeddings is not None:
        candidates = build_candidates(
            document,
            block_embeddings,
            start,
            end,
            _window_blocks(span, config),
            config,
        )
        balanced = [
            candidate
            for candidate in candidates
            if _balanced_split(document, start, candidate.gap_index, end, config)
        ]
        if balanced:
            candidate = max(balanced, key=lambda item: item.score)
            return candidate.gap_index, _candidate_debug(candidate)

    gap_index = _size_split_candidate(document, span, config)
    if gap_index is None:
        return None
    return gap_index, _fallback_debug(document, span, gap_index)


def _split_oversized_spans(
    document: Document,
    spans: list[tuple[int, int]],
    config: SegmentationConfig,
    block_embeddings: np.ndarray | None,
    boundary_debug: dict[int, BoundaryDebug],
) -> tuple[list[tuple[int, int]], list[dict[str, object]]]:
    repaired: list[tuple[int, int]] = []
    warnings: list[dict[str, object]] = []
    pending = list(spans)

    while pending:
        span = pending.pop(0)
        token_count = _span_tokens(document, span)
        if token_count <= config.target_max_tokens or span[1] - span[0] < 2:
            repaired.append(span)
            if token_count > config.target_max_tokens:
                warnings.append(
                    {
                        "start": span[0],
                        "end": span[1],
                        "token_count": token_count,
                        "reason": "no_internal_boundary",
                    }
                )
            continue

        split = _split_candidate(document, span, config, block_embeddings)
        if split is None:
            repaired.append(span)
            warnings.append(
                {
                    "start": span[0],
                    "end": span[1],
                    "token_count": token_count,
                    "reason": "no_balanced_size_candidate",
                }
            )
            continue

        gap_index, debug = split
        existing = boundary_debug.get(gap_index)
        if existing is not None:
            reasons = list(dict.fromkeys([*existing.reasons, *debug.reasons]))
            components = {**existing.score_components, **debug.score_components}
            debug = BoundaryDebug(
                confidence=max(existing.confidence, debug.confidence),
                reasons=reasons,
                score_components=components,
            )
        boundary_debug[gap_index] = debug
        pending.insert(0, (gap_index, span[1]))
        pending.insert(0, (span[0], gap_index))

    return repaired, warnings


def repair_spans_with_diagnostics(
    document: Document,
    spans: list[tuple[int, int]],
    config: SegmentationConfig,
    *,
    block_embeddings: np.ndarray | None = None,
    boundary_debug: dict[int | str, BoundaryDebug | dict[str, Any]] | None = None,
) -> RepairResult:
    debug = _normalize_boundary_debug(boundary_debug)
    if not spans:
        return RepairResult(spans=[], boundary_debug=debug, warnings=[])

    repaired = _merge_tiny_spans(
        document,
        spans,
        config,
        block_embeddings,
        debug,
    )
    repaired, warnings = _split_oversized_spans(
        document,
        repaired,
        config,
        block_embeddings,
        debug,
    )
    return RepairResult(spans=repaired, boundary_debug=debug, warnings=warnings)


def repair_spans(
    document: Document,
    spans: list[tuple[int, int]],
    config: SegmentationConfig,
    *,
    block_embeddings: np.ndarray | None = None,
    boundary_debug: dict[int | str, BoundaryDebug | dict[str, Any]] | None = None,
) -> list[tuple[int, int]]:
    return repair_spans_with_diagnostics(
        document,
        spans,
        config,
        block_embeddings=block_embeddings,
        boundary_debug=boundary_debug,
    ).spans
