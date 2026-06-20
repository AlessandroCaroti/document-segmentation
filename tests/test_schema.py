from docseg.schema import (
    Block,
    BoundaryDebug,
    Document,
    Segment,
    SegmentationResult,
    Sentence,
)


def test_document_block_sentence_relationships() -> None:
    sentence = Sentence(id=0, text="Alpha topic.", block_id=0)
    block = Block(
        id=0,
        text="Alpha topic.",
        kind="paragraph",
        sentence_ids=[0],
        token_count=3,
        refs={"page": 1},
        heading_path=["Intro"],
    )
    document = Document(
        path="sample.txt",
        format="txt",
        blocks=[block],
        sentences=[sentence],
    )

    assert document.num_sentences == 1
    assert document.total_tokens == 3
    assert document.blocks[0].heading_path == ["Intro"]


def test_segmentation_result_serializes_debug_fields() -> None:
    segment = Segment(
        segment_id=0,
        parent_region_id=0,
        text="Alpha topic.",
        sentence_range=(0, 1),
        block_range=(0, 1),
        token_count=3,
        start_ref={"page": 1},
        end_ref={"page": 1},
        confidence=0.88,
        boundary_before=BoundaryDebug(
            confidence=0.73,
            reasons=["semantic_valley", "target_size"],
            score_components={"semantic_valley_depth": 0.7},
        ),
    )
    result = SegmentationResult(
        source="sample.txt",
        format="txt",
        num_sentences=1,
        config={"target_min_tokens": 600},
        warning=None,
        diagnostics={"num_segments": 1},
        segments=[segment],
    )

    payload = result.to_dict()

    assert payload["segments"][0]["block_range"] == [0, 1]
    assert payload["segments"][0]["boundary_before"]["reasons"] == [
        "semantic_valley",
        "target_size",
    ]
    assert payload["diagnostics"] == {"num_segments": 1}
