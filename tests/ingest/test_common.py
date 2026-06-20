from docseg.ingest.common import (
    build_document_from_blocks,
    estimate_tokens,
    normalize_text,
    split_sentences,
)


def test_normalize_text_collapses_whitespace() -> None:
    assert normalize_text(" A\n\n  B\t C ") == "A B C"


def test_split_sentences_keeps_sentence_order() -> None:
    assert split_sentences("One topic. Two topic? Three topic!") == [
        "One topic.",
        "Two topic?",
        "Three topic!",
    ]


def test_estimate_tokens_is_positive_for_nonempty_text() -> None:
    assert estimate_tokens("alpha beta gamma") >= 3


def test_build_document_from_blocks_assigns_sentence_ids() -> None:
    document = build_document_from_blocks(
        path="sample.txt",
        format_name="txt",
        raw_blocks=[
            {
                "text": "Heading",
                "kind": "heading",
                "refs": {"page": 1},
                "heading_path": ["Heading"],
            },
            {
                "text": "Alpha starts here. Alpha continues.",
                "kind": "paragraph",
                "refs": {"page": 1},
                "heading_path": ["Heading"],
            },
        ],
    )

    assert len(document.blocks) == 2
    assert len(document.sentences) == 3
    assert document.blocks[1].sentence_ids == [1, 2]
    assert document.sentences[2].block_id == 1


def test_build_document_from_blocks_warns_when_text_is_only_whitespace() -> None:
    document = build_document_from_blocks(
        path="sample.txt",
        format_name="txt",
        raw_blocks=[
            {
                "text": "   \n\t  ",
                "kind": "paragraph",
            }
        ],
    )

    assert document.blocks[0].text == ""
    assert document.sentences == []
    assert document.warning == "No extractable text blocks found."


def test_build_document_from_blocks_copies_metadata() -> None:
    metadata = {"source": "scanner"}

    document = build_document_from_blocks(
        path="sample.txt",
        format_name="txt",
        raw_blocks=[{"text": "Alpha.", "kind": "paragraph"}],
        metadata=metadata,
    )

    metadata["source"] = "mutated"

    assert document.metadata == {"source": "scanner"}
