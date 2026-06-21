from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from docseg.schema import Document
from docseg.segment.config import SegmentationConfig

_SECTION_NUMBER_RE = re.compile(r"^\s*(\d+\.)+\s+")
_NOISY_FLAGS = {"header", "footer", "page_number", "ocr_noise", "boilerplate"}


@dataclass(slots=True)
class BoundaryCandidate:
    gap_index: int
    semantic_valley_depth: float
    coherence_gain: float
    structural_prior: float
    size_prior: float
    orphan_penalty: float
    extraction_noise_penalty: float
    score: float
    reasons: list[str]


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return float(np.dot(left, right) / (left_norm * right_norm))


def _mean_vector(embeddings: np.ndarray) -> np.ndarray:
    if len(embeddings) == 0:
        width = embeddings.shape[1] if embeddings.ndim == 2 else 0
        return np.zeros((width,), dtype=np.float32)
    return embeddings.mean(axis=0)


def _window_similarity(
    embeddings: np.ndarray,
    gap_index: int,
    start: int,
    end: int,
    window_blocks: int,
) -> float:
    left_start = max(start, gap_index - window_blocks)
    right_end = min(end, gap_index + window_blocks)
    left = _mean_vector(embeddings[left_start:gap_index])
    right = _mean_vector(embeddings[gap_index:right_end])
    return cosine_similarity(left, right)


def _local_valley_depth(scores: list[float], position: int, radius: int = 2) -> float:
    valley = scores[position]
    region = scores[max(0, position - radius) : min(len(scores), position + radius + 1)]
    left_peak = max(scores[max(0, position - radius) : position + 1])
    right_peak = max(scores[position : min(len(scores), position + radius + 1)])
    region_range = max(region) - min(region)
    if region_range <= 0.0:
        return 0.0
    raw_depth = max(0.0, (left_peak - valley) + (right_peak - valley))
    return min(1.0, raw_depth / (2.0 * region_range))


def _coherence_gain(
    embeddings: np.ndarray, start: int, gap_index: int, end: int
) -> float:
    whole_region = embeddings[start:end]
    left_region = embeddings[start:gap_index]
    right_region = embeddings[gap_index:end]

    def _average_similarity(region: np.ndarray) -> float:
        if len(region) == 0:
            return 0.0
        centroid = _mean_vector(region)
        return float(
            np.mean([cosine_similarity(vector, centroid) for vector in region])
        )

    whole_similarity = _average_similarity(whole_region)
    split_similarity = (
        (_average_similarity(left_region) * len(left_region))
        + (_average_similarity(right_region) * len(right_region))
    ) / max(1, len(whole_region))
    return max(0.0, split_similarity - whole_similarity)


def _structural_prior(document: Document, gap_index: int) -> tuple[float, list[str]]:
    prev_block = document.blocks[gap_index - 1]
    next_block = document.blocks[gap_index]
    score = 0.0
    reasons: list[str] = []

    if next_block.kind == "heading":
        score += 0.7
        reasons.append("heading_prior")
    if next_block.structural.get("heading_level") == 1:
        score += 0.2
        reasons.append("top_heading")
    if _SECTION_NUMBER_RE.match(next_block.text):
        score += 0.3
        reasons.append("section_number")

    prev_page = prev_block.refs.get("page", prev_block.structural.get("page_num"))
    next_page = next_block.refs.get("page", next_block.structural.get("page_num"))
    if prev_page != next_page and next_page is not None:
        score += 0.1
        reasons.append("page_transition")

    prev_slide = prev_block.refs.get("slide", prev_block.structural.get("slide_num"))
    next_slide = next_block.refs.get("slide", next_block.structural.get("slide_num"))
    if prev_slide != next_slide and next_slide is not None:
        score += 0.2
        reasons.append("slide_transition")

    return min(score, 1.0), reasons


def _size_prior(
    document: Document, start: int, gap_index: int, config: SegmentationConfig
) -> float:
    token_count = sum(block.token_count for block in document.blocks[start:gap_index])
    midpoint = (config.target_min_tokens + config.target_max_tokens) / 2.0
    target_range = max(1.0, float(config.target_max_tokens - config.target_min_tokens))
    if token_count <= 0:
        return 0.0
    if config.target_min_tokens <= token_count <= config.target_max_tokens:
        return 1.0
    distance = abs(token_count - midpoint) / target_range
    return max(0.0, 1.0 - distance)


def _orphan_penalty(
    document: Document,
    start: int,
    gap_index: int,
    end: int,
    config: SegmentationConfig,
) -> float:
    left_tokens = sum(block.token_count for block in document.blocks[start:gap_index])
    right_tokens = sum(block.token_count for block in document.blocks[gap_index:end])
    penalty = 0.0

    if left_tokens < config.min_segment_tokens:
        penalty += 0.6
    if right_tokens < config.min_segment_tokens:
        penalty += 0.6
    if gap_index - start == 1 and document.blocks[start].kind == "heading":
        penalty += 0.4

    return min(penalty, 1.0)


def _noise_penalty(document: Document, gap_index: int) -> float:
    flags = (
        document.blocks[gap_index - 1].noise_flags + document.blocks[gap_index].noise_flags
    )
    return min(1.0, 0.25 * sum(1 for flag in flags if flag in _NOISY_FLAGS))


def build_candidates(
    document: Document,
    block_embeddings: np.ndarray,
    start: int,
    end: int,
    window_blocks: int,
    config: SegmentationConfig,
) -> list[BoundaryCandidate]:
    num_blocks = len(document.blocks)
    if not 0 <= start <= end <= num_blocks:
        raise ValueError("document region is out of bounds")
    if block_embeddings.ndim != 2:
        raise ValueError("block_embeddings must be a 2D array")
    if block_embeddings.shape[0] != num_blocks:
        raise ValueError("block_embeddings must align with document.blocks")

    if end - start < 2:
        return []

    similarities = [
        _window_similarity(block_embeddings, gap_index, start, end, window_blocks)
        for gap_index in range(start + 1, end)
    ]
    candidates: list[BoundaryCandidate] = []
    weights = config.weights

    for offset, gap_index in enumerate(range(start + 1, end)):
        semantic = _local_valley_depth(similarities, offset)
        gain = _coherence_gain(block_embeddings, start, gap_index, end)
        structural, structural_reasons = _structural_prior(document, gap_index)
        size = _size_prior(document, start, gap_index, config)
        orphan = _orphan_penalty(document, start, gap_index, end, config)
        noise = _noise_penalty(document, gap_index)

        score = (
            weights.semantic * semantic
            + weights.gain * gain
            + weights.structure * structural
            + weights.size * size
            - weights.orphan * orphan
            - weights.noise * noise
        )

        reasons = list(structural_reasons)
        if semantic > 0.05:
            reasons.append("semantic_valley")
        if size > 0.7:
            reasons.append("target_size")

        candidates.append(
            BoundaryCandidate(
                gap_index=gap_index,
                semantic_valley_depth=semantic,
                coherence_gain=gain,
                structural_prior=structural,
                size_prior=size,
                orphan_penalty=orphan,
                extraction_noise_penalty=noise,
                score=score,
                reasons=reasons,
            )
        )

    return candidates
