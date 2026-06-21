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


def _debug_from_candidate(candidate: BoundaryCandidate) -> BoundaryDebug:
    confidence = max(0.0, min(1.0, candidate.score))
    return BoundaryDebug(
        confidence=confidence,
        reasons=candidate.reasons,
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
) -> tuple[list[tuple[int, int]], dict[int, BoundaryDebug]]:
    token_count = _region_tokens(document, start, end)
    if token_count <= config.target_max_tokens or end - start < 2:
        return [(start, end)], {}

    window = config.fine_window_blocks if fine else config.coarse_window_blocks
    window_blocks = window or _auto_window(end - start, fine=fine)
    min_score = config.fine_min_score if fine else config.coarse_min_score
    candidates = build_candidates(
        document, block_embeddings, start, end, window_blocks, config
    )
    best = _select_best_candidate(candidates, min_score)
    if best is None:
        if fine:
            return [(start, end)], {}
        forced = max(candidates, key=lambda candidate: candidate.size_prior, default=None)
        if forced is None:
            return [(start, end)], {}
        best = forced

    left_spans, left_debug = _split_region(
        document, block_embeddings, start, best.gap_index, config, fine=True
    )
    right_spans, right_debug = _split_region(
        document, block_embeddings, best.gap_index, end, config, fine=True
    )
    debug = {**left_debug, **right_debug, best.gap_index: _debug_from_candidate(best)}
    return [*left_spans, *right_spans], debug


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
        }

    spans, boundary_debug = _split_region(
        document,
        block_embeddings,
        0,
        len(document.blocks),
        config,
        fine=False,
    )
    diagnostics = {
        "num_coarse_regions": max(1, len(spans)),
        "num_final_segments": len(spans),
        "boundary_debug": {
            str(gap): debug.to_dict() for gap, debug in sorted(boundary_debug.items())
        },
        "config": config.to_dict(),
    }
    return spans, diagnostics
