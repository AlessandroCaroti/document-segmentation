from docseg.ingest.common import build_document_from_blocks
from docseg.schema import BoundaryDebug
from docseg.segment.config import SegmentationConfig
from docseg.segment.repair import repair_spans, repair_spans_with_diagnostics
import numpy as np


def test_repair_returns_empty_spans() -> None:
    document = build_document_from_blocks("sample.txt", "txt", [])

    assert repair_spans(document, [], SegmentationConfig()) == []


def test_repair_merges_tiny_heading_with_following_body() -> None:
    document = build_document_from_blocks(
        "sample.txt",
        "txt",
        [
            {"text": "Heading", "kind": "heading"},
            {"text": "Alpha body " * 100, "kind": "paragraph"},
        ],
    )
    spans = repair_spans(
        document,
        [(0, 1), (1, 2)],
        SegmentationConfig(min_segment_tokens=20),
    )

    assert spans == [(0, 2)]


def test_repair_keeps_reasonable_spans() -> None:
    document = build_document_from_blocks(
        "sample.txt",
        "txt",
        [
            {"text": "Alpha body " * 100, "kind": "paragraph"},
            {"text": "Beta body " * 100, "kind": "paragraph"},
        ],
    )
    spans = repair_spans(
        document,
        [(0, 1), (1, 2)],
        SegmentationConfig(min_segment_tokens=20),
    )

    assert spans == [(0, 1), (1, 2)]


def test_repair_merges_tiny_final_span_into_previous_span() -> None:
    document = build_document_from_blocks(
        "sample.txt",
        "txt",
        [
            {"text": "Alpha body " * 100, "kind": "paragraph"},
            {"text": "Tiny", "kind": "paragraph"},
        ],
    )
    spans = repair_spans(
        document,
        [(0, 1), (1, 2)],
        SegmentationConfig(min_segment_tokens=20),
    )

    assert spans == [(0, 2)]


def test_repair_merges_adjacent_tiny_heading_with_following_body() -> None:
    document = build_document_from_blocks(
        "sample.txt",
        "txt",
        [
            {"text": "Tiny", "kind": "paragraph"},
            {"text": "Heading", "kind": "heading"},
            {"text": "Alpha body " * 100, "kind": "paragraph"},
        ],
    )
    spans = repair_spans(
        document,
        [(0, 1), (1, 2), (2, 3)],
        SegmentationConfig(min_segment_tokens=20),
    )

    assert spans == [(0, 3)]


def test_repair_merges_tiny_span_into_more_semantically_compatible_neighbor() -> None:
    document = build_document_from_blocks(
        "sample.txt",
        "txt",
        [
            {"text": "Alpha body " * 80, "kind": "paragraph"},
            {"text": "Alpha note", "kind": "paragraph"},
            {"text": "Beta body " * 80, "kind": "paragraph"},
        ],
    )
    embeddings = np.array(
        [
            [1.0, 0.0],
            [0.95, 0.05],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )

    spans = repair_spans(
        document,
        [(0, 1), (1, 2), (2, 3)],
        SegmentationConfig(min_segment_tokens=20),
        block_embeddings=embeddings,
    )

    assert spans == [(0, 2), (2, 3)]


def test_repair_splits_oversized_span_and_reports_boundary_reason() -> None:
    document = build_document_from_blocks(
        "sample.txt",
        "txt",
        [
            {"text": "Alpha body " * 70, "kind": "paragraph"},
            {"text": "Alpha more " * 70, "kind": "paragraph"},
            {"text": "Beta body " * 70, "kind": "paragraph"},
            {"text": "Beta more " * 70, "kind": "paragraph"},
        ],
    )
    embeddings = np.array(
        [
            [1.0, 0.0],
            [0.9, 0.1],
            [0.0, 1.0],
            [0.1, 0.9],
        ],
        dtype=np.float32,
    )

    result = repair_spans_with_diagnostics(
        document,
        [(0, 4)],
        SegmentationConfig(
            target_min_tokens=250,
            target_max_tokens=360,
            min_segment_tokens=40,
            fine_window_blocks=1,
        ),
        block_embeddings=embeddings,
        boundary_debug={
            2: BoundaryDebug(
                confidence=0.42,
                reasons=["semantic_valley"],
                score_components={"semantic_valley_depth": 0.5},
            )
        },
    )

    assert result.spans == [(0, 2), (2, 4)]
    assert "repair_split_oversized" in result.boundary_debug[2].reasons
    assert 0.0 <= result.boundary_debug[2].confidence <= 1.0
    assert result.boundary_debug[2].score_components["size_prior"] > 0.0
