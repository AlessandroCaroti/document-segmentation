from __future__ import annotations

import numpy as np

from docseg.schema import BoundaryDebug, Document
from docseg.segment.config import SegmentationConfig
from docseg.segment.features import BoundaryCandidate, build_candidates


def _region_tokens(document: Document, start: int, end: int) -> int:
    return sum(block.token_count for block in document.blocks[start:end])


def _auto_window(region_size: int, fine: bool) -> int:
    if fine:
        return max(1, min(5, region_size // 4 or 1))
    return max(2, min(12, region_size // 8 or 2))


def _select_best_candidate(
    candidates: list[BoundaryCandidate],
    min_score: float,
) -> BoundaryCandidate | None:
    eligible = [candidate for candidate in candidates if candidate.score >= min_score]
    if not eligible:
        return None
    return max(eligible, key=lambda candidate: candidate.score)


def _balanced_candidate(
    document: Document,
    start: int,
    gap_index: int,
    end: int,
    config: SegmentationConfig,
) -> bool:
    left_tokens = _region_tokens(document, start, gap_index)
    right_tokens = _region_tokens(document, gap_index, end)
    return (
        left_tokens >= config.min_segment_tokens
        and right_tokens >= config.min_segment_tokens
    )


def _select_forced_size_candidate(
    candidates: list[BoundaryCandidate],
    document: Document,
    start: int,
    end: int,
    config: SegmentationConfig,
    require_balanced: bool,
) -> BoundaryCandidate | None:
    eligible = [
        candidate
        for candidate in candidates
        if not require_balanced
        or _balanced_candidate(document, start, candidate.gap_index, end, config)
    ]
    return max(eligible, key=lambda candidate: candidate.size_prior, default=None)


def _debug_from_candidate(
    candidate: BoundaryCandidate, forced: bool = False
) -> BoundaryDebug:
    confidence = max(0.0, min(1.0, candidate.score))
    reasons = list(candidate.reasons)
    if forced and "forced_size_split" not in reasons:
        reasons.append("forced_size_split")
    return BoundaryDebug(
        confidence=confidence,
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


def _split_region(
    document: Document,
    block_embeddings: np.ndarray,
    start: int,
    end: int,
    config: SegmentationConfig,
    fine: bool,
) -> tuple[
    list[tuple[int, int]],
    dict[int, BoundaryDebug],
    list[dict[str, object]],
]:
    token_count = _region_tokens(document, start, end)
    if token_count <= config.target_max_tokens:
        return [(start, end)], {}, []
    if end - start < 2:
        return [
            (start, end)
        ], {}, [
            {
                "start": start,
                "end": end,
                "token_count": token_count,
                "reason": "no_internal_boundary",
            }
        ]

    window = config.fine_window_blocks if fine else config.coarse_window_blocks
    window_blocks = window or _auto_window(end - start, fine=fine)
    min_score = config.fine_min_score if fine else config.coarse_min_score
    candidates = build_candidates(
        document, block_embeddings, start, end, window_blocks, config
    )
    best = _select_best_candidate(candidates, min_score)
    forced = False
    if best is None:
        best = _select_forced_size_candidate(
            candidates,
            document,
            start,
            end,
            config,
            require_balanced=fine,
        )
        if best is None:
            return [
                (start, end)
            ], {}, [
                {
                    "start": start,
                    "end": end,
                    "token_count": token_count,
                    "reason": "no_balanced_size_candidate",
                }
            ]
        forced = True

    left_spans, left_debug, left_unsplit = _split_region(
        document, block_embeddings, start, best.gap_index, config, fine=True
    )
    right_spans, right_debug, right_unsplit = _split_region(
        document, block_embeddings, best.gap_index, end, config, fine=True
    )
    debug = {
        **left_debug,
        **right_debug,
        best.gap_index: _debug_from_candidate(best, forced=forced),
    }
    return [*left_spans, *right_spans], debug, [*left_unsplit, *right_unsplit]


def _split_coarse_region(
    document: Document,
    block_embeddings: np.ndarray,
    start: int,
    end: int,
    config: SegmentationConfig,
) -> tuple[list[tuple[int, int]], dict[int, BoundaryDebug]]:
    token_count = _region_tokens(document, start, end)
    if token_count <= config.target_max_tokens or end - start < 2:
        return [(start, end)], {}

    window_blocks = config.coarse_window_blocks or _auto_window(end - start, fine=False)
    candidates = build_candidates(
        document, block_embeddings, start, end, window_blocks, config
    )
    best = _select_best_candidate(candidates, config.coarse_min_score)
    forced = False
    if best is None:
        best = _select_forced_size_candidate(
            candidates,
            document,
            start,
            end,
            config,
            require_balanced=False,
        )
        forced = best is not None
    if best is None:
        return [(start, end)], {}

    return (
        [(start, best.gap_index), (best.gap_index, end)],
        {best.gap_index: _debug_from_candidate(best, forced=forced)},
    )


def segment_blocks(
    document: Document,
    block_embeddings: np.ndarray,
    config: SegmentationConfig,
) -> tuple[list[tuple[int, int]], dict[str, object]]:
    if not document.blocks:
        return [], {
            "num_coarse_regions": 0,
            "num_final_segments": 0,
            "boundary_debug": {},
            "unsplit_oversized_regions": [],
            "config": config.to_dict(),
        }

    coarse_spans, boundary_debug = _split_coarse_region(
        document,
        block_embeddings,
        0,
        len(document.blocks),
        config,
    )
    spans: list[tuple[int, int]] = []
    unsplit_oversized_regions: list[dict[str, object]] = []
    for start, end in coarse_spans:
        region_spans, region_debug, region_unsplit = _split_region(
            document,
            block_embeddings,
            start,
            end,
            config,
            fine=True,
        )
        spans.extend(region_spans)
        boundary_debug.update(region_debug)
        unsplit_oversized_regions.extend(region_unsplit)

    diagnostics = {
        "num_coarse_regions": len(coarse_spans),
        "num_final_segments": len(spans),
        "boundary_debug": {
            str(gap): debug.to_dict() for gap, debug in sorted(boundary_debug.items())
        },
        "unsplit_oversized_regions": unsplit_oversized_regions,
        "config": config.to_dict(),
    }
    return spans, diagnostics
