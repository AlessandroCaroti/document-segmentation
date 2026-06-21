import numpy as np
import pytest

from docseg.ingest.common import build_document_from_blocks
from docseg.segment.config import SegmentationConfig
from docseg.segment.features import (
    _coherence_gain,
    _orphan_penalty,
    _size_prior,
    build_candidates,
    cosine_similarity,
)


def test_cosine_similarity_returns_zero_for_zero_norm_vector() -> None:
    result = cosine_similarity(np.array([0.0, 0.0]), np.array([1.0, 0.0]))

    assert result == 0.0


def test_build_candidates_scores_heading_boundary() -> None:
    document = build_document_from_blocks(
        path="sample.md",
        format_name="md",
        raw_blocks=[
            {
                "text": "Introductory context and setup for the topic.",
                "kind": "paragraph",
            },
            {
                "text": "2. Methods",
                "kind": "heading",
                "heading_path": ["2. Methods"],
                "structural": {"page_num": 2},
            },
            {
                "text": "Method details continue after the heading.",
                "kind": "paragraph",
                "heading_path": ["2. Methods"],
                "structural": {"page_num": 2},
            },
        ],
    )
    block_embeddings = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    candidates = build_candidates(
        document=document,
        block_embeddings=block_embeddings,
        start=0,
        end=3,
        window_blocks=1,
        config=SegmentationConfig(),
    )

    candidate = next(item for item in candidates if item.gap_index == 1)

    assert candidate.structural_prior > 0.0
    assert candidate.score > 0.0


def test_coherence_gain_rewards_clean_split_over_whole_region() -> None:
    embeddings = np.array(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )

    gain = _coherence_gain(embeddings, start=0, gap_index=2, end=4)

    assert gain > 0.0


def test_size_prior_scales_distance_by_target_range() -> None:
    document = build_document_from_blocks(
        path="size.txt",
        format_name="txt",
        raw_blocks=[
            {"text": "left", "kind": "paragraph"},
            {"text": "right", "kind": "paragraph"},
        ],
    )
    document.blocks[0].token_count = 450
    config = SegmentationConfig(target_min_tokens=600, target_max_tokens=1200)

    prior = _size_prior(document, start=0, gap_index=1, config=config)

    assert prior == 0.25


def test_orphan_penalty_only_adds_heading_penalty_for_heading_only_left_side() -> None:
    document = build_document_from_blocks(
        path="orphan.md",
        format_name="md",
        raw_blocks=[
            {"text": "Intro paragraph.", "kind": "paragraph"},
            {"text": "Section Title", "kind": "heading"},
            {"text": "Body paragraph.", "kind": "paragraph"},
        ],
    )
    for block in document.blocks:
        block.token_count = 200

    penalty = _orphan_penalty(
        document,
        start=0,
        gap_index=2,
        end=3,
        config=SegmentationConfig(min_segment_tokens=120),
    )

    assert penalty == 0.0


def test_build_candidates_emits_reasons_and_noise_penalty() -> None:
    document = build_document_from_blocks(
        path="noisy.md",
        format_name="md",
        raw_blocks=[
            {
                "text": "Introductory text before the new section.",
                "kind": "paragraph",
                "noise_flags": ["header"],
            },
            {
                "text": "2. Methods",
                "kind": "heading",
                "heading_path": ["2. Methods"],
                "structural": {"heading_level": 1, "page_num": 2},
                "noise_flags": ["page_number"],
            },
            {
                "text": "Methods details continue here.",
                "kind": "paragraph",
                "heading_path": ["2. Methods"],
                "structural": {"page_num": 2},
            },
        ],
    )
    block_embeddings = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    document.blocks[0].token_count = 900
    document.blocks[1].token_count = 300
    document.blocks[2].token_count = 300

    candidates = build_candidates(
        document=document,
        block_embeddings=block_embeddings,
        start=0,
        end=3,
        window_blocks=1,
        config=SegmentationConfig(),
    )

    candidate = next(item for item in candidates if item.gap_index == 1)

    assert candidate.reasons == [
        "heading_prior",
        "top_heading",
        "section_number",
        "page_transition",
        "semantic_valley",
        "target_size",
    ]
    assert candidate.extraction_noise_penalty == 0.5
    assert candidate.gap_index == 1


def test_semantic_valley_depth_is_normalized_to_unit_range() -> None:
    document = build_document_from_blocks(
        path="contrast.txt",
        format_name="txt",
        raw_blocks=[
            {"text": "Alpha one.", "kind": "paragraph"},
            {"text": "Alpha two.", "kind": "paragraph"},
            {"text": "Beta one.", "kind": "paragraph"},
            {"text": "Beta two.", "kind": "paragraph"},
        ],
    )
    block_embeddings = np.array(
        [
            [5.0, 0.0],
            [5.0, 0.0],
            [0.0, 5.0],
            [0.0, 5.0],
        ],
        dtype=np.float32,
    )

    candidates = build_candidates(
        document=document,
        block_embeddings=block_embeddings,
        start=0,
        end=4,
        window_blocks=1,
        config=SegmentationConfig(),
    )

    assert all(0.0 <= candidate.semantic_valley_depth <= 1.0 for candidate in candidates)
    assert next(candidate for candidate in candidates if candidate.gap_index == 2).semantic_valley_depth == 1.0


def test_build_candidates_penalizes_heading_only_left_fragment() -> None:
    document = build_document_from_blocks(
        path="heading-only.md",
        format_name="md",
        raw_blocks=[
            {"text": "Section Title", "kind": "heading"},
            {"text": "Body paragraph.", "kind": "paragraph"},
            {"text": "More body paragraph.", "kind": "paragraph"},
        ],
    )
    for block in document.blocks:
        block.token_count = 200

    candidates = build_candidates(
        document=document,
        block_embeddings=np.array(
            [
                [1.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
            ],
            dtype=np.float32,
        ),
        start=0,
        end=3,
        window_blocks=1,
        config=SegmentationConfig(min_segment_tokens=120),
    )

    candidate = next(item for item in candidates if item.gap_index == 1)

    assert candidate.orphan_penalty > 0.0


def test_build_candidates_rejects_misaligned_embedding_shape() -> None:
    document = build_document_from_blocks(
        path="shape.txt",
        format_name="txt",
        raw_blocks=[
            {"text": "Alpha.", "kind": "paragraph"},
            {"text": "Beta.", "kind": "paragraph"},
            {"text": "Gamma.", "kind": "paragraph"},
        ],
    )

    with pytest.raises(ValueError, match="block_embeddings"):
        build_candidates(
            document=document,
            block_embeddings=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
            start=0,
            end=3,
            window_blocks=1,
            config=SegmentationConfig(),
        )
