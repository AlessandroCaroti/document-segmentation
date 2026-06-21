from docseg.ingest.common import build_document_from_blocks
from docseg.segment.config import SegmentationConfig
from docseg.segment.repair import repair_spans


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
