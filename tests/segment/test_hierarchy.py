import numpy as np

from docseg.ingest.common import build_document_from_blocks
from docseg.segment.config import SegmentationConfig
from docseg.segment.hierarchy import segment_blocks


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
