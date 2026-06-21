import numpy as np

from docseg.ingest.common import build_document_from_blocks
from docseg.segment.config import SegmentationConfig
from docseg.segment.hierarchy import segment_blocks


def test_empty_document_returns_full_diagnostics() -> None:
    config = SegmentationConfig(target_min_tokens=10, target_max_tokens=20)
    document = build_document_from_blocks("empty.txt", "txt", [])

    spans, diagnostics = segment_blocks(
        document, np.zeros((0, 2), dtype=np.float32), config
    )

    assert spans == []
    assert diagnostics == {
        "num_coarse_regions": 0,
        "num_final_segments": 0,
        "boundary_debug": {},
        "unsplit_oversized_regions": [],
        "config": config.to_dict(),
    }


def test_short_document_returns_single_region() -> None:
    document = build_document_from_blocks(
        "sample.txt",
        "txt",
        [{"text": "Alpha.", "kind": "paragraph"}],
    )
    spans, diagnostics = segment_blocks(
        document, np.array([[1.0, 0.0]], dtype=np.float32), SegmentationConfig()
    )

    assert spans == [(0, 1)]
    assert diagnostics["num_final_segments"] == 1


def test_oversized_single_block_reports_indivisible_region() -> None:
    document = build_document_from_blocks(
        "sample.txt",
        "txt",
        [{"text": "Alpha text " * 80, "kind": "paragraph"}],
    )
    config = SegmentationConfig(
        target_min_tokens=40, target_max_tokens=120, min_segment_tokens=20
    )

    spans, diagnostics = segment_blocks(
        document, np.array([[1.0, 0.0]], dtype=np.float32), config
    )

    assert spans == [(0, 1)]
    assert diagnostics["num_final_segments"] == 1
    assert diagnostics["unsplit_oversized_regions"] == [
        {
            "start": 0,
            "end": 1,
            "token_count": 184,
            "reason": "no_internal_boundary",
        }
    ]


def test_heading_boundary_splits_oversized_region() -> None:
    document = build_document_from_blocks(
        "sample.txt",
        "txt",
        [
            {"text": "Alpha text " * 80, "kind": "paragraph"},
            {
                "text": "New Section",
                "kind": "heading",
                "structural": {"heading_level": 1},
            },
            {"text": "Beta text " * 80, "kind": "paragraph"},
        ],
    )
    embeddings = np.array(
        [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], dtype=np.float32
    )
    config = SegmentationConfig(
        target_min_tokens=40, target_max_tokens=120, min_segment_tokens=20
    )

    spans, diagnostics = segment_blocks(document, embeddings, config)

    assert spans == [(0, 1), (1, 3)]
    assert diagnostics["num_coarse_regions"] >= 1
    assert diagnostics["boundary_debug"]["1"]["reasons"] == [
        "heading_prior",
        "top_heading",
        "semantic_valley",
    ]
    assert diagnostics["unsplit_oversized_regions"] == [
        {
            "start": 0,
            "end": 1,
            "token_count": 184,
            "reason": "no_internal_boundary",
        },
        {
            "start": 1,
            "end": 3,
            "token_count": 186,
            "reason": "no_balanced_size_candidate",
        }
    ]
    assert diagnostics["config"] == config.to_dict()


def test_coarse_region_count_tracks_regions_before_fine_splits() -> None:
    document = build_document_from_blocks(
        "sample.txt",
        "txt",
        [
            {"text": "Alpha text " * 80, "kind": "paragraph"},
            {
                "text": "New Section",
                "kind": "heading",
                "structural": {"heading_level": 1},
            },
            {"text": "Beta text " * 80, "kind": "paragraph"},
            {"text": "Gamma text " * 80, "kind": "paragraph"},
        ],
    )
    embeddings = np.array(
        [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]], dtype=np.float32
    )
    config = SegmentationConfig(
        target_min_tokens=40,
        target_max_tokens=240,
        min_segment_tokens=20,
        fine_min_score=999.0,
    )

    spans, diagnostics = segment_blocks(document, embeddings, config)

    assert spans == [(0, 1), (1, 3), (3, 4)]
    assert diagnostics["num_coarse_regions"] == 2
    assert diagnostics["num_final_segments"] == 3


def test_fine_split_forces_size_candidate_when_region_remains_oversized() -> None:
    document = build_document_from_blocks(
        "sample.txt",
        "txt",
        [
            {"text": "Alpha text " * 80, "kind": "paragraph"},
            {
                "text": "New Section",
                "kind": "heading",
                "structural": {"heading_level": 1},
            },
            {"text": "Beta text " * 80, "kind": "paragraph"},
            {"text": "Gamma text " * 80, "kind": "paragraph"},
        ],
    )
    embeddings = np.array(
        [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]], dtype=np.float32
    )
    config = SegmentationConfig(
        target_min_tokens=40,
        target_max_tokens=240,
        min_segment_tokens=20,
        fine_min_score=999.0,
    )

    spans, diagnostics = segment_blocks(document, embeddings, config)

    assert spans == [(0, 1), (1, 3), (3, 4)]
    assert "forced_size_split" in diagnostics["boundary_debug"]["3"]["reasons"]
