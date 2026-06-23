from __future__ import annotations

from docseg.label.topics import assign_labels, keywords_for_text
from docseg.schema import Segment


def test_keywords_for_text_ignores_short_stop_words() -> None:
    assert keywords_for_text("the alpha alpha beta of")[:2] == ["alpha", "beta"]


def test_assign_labels_mutates_segments_with_keyword_label() -> None:
    segment = Segment(
        segment_id=0,
        parent_region_id=0,
        text="alpha alpha beta",
        sentence_range=(0, 1),
        block_range=(0, 1),
        token_count=3,
        start_ref={},
        end_ref={},
        confidence=1.0,
    )

    assign_labels([segment])

    assert segment.topic_id is None
    assert segment.topic_label == "alpha beta"
    assert segment.topic_keywords == ["alpha", "beta"]
