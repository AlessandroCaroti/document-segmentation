import numpy as np

from docseg.ingest.common import build_document_from_blocks
from docseg.segment.config import SegmentationConfig
from docseg.segment.embed import FakeHashEmbedder, embed_document_blocks


class ZeroEmbedder:
    def __init__(self, dim: int) -> None:
        self.dim = dim

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.zeros((len(texts), self.dim), dtype=np.float32)


def test_fake_hash_embedder_is_deterministic_and_normalized() -> None:
    embedder = FakeHashEmbedder(dim=8)

    embeddings_a = embedder.encode(["alpha", "beta"])
    embeddings_b = embedder.encode(["alpha", "beta"])

    assert embeddings_a.shape == (2, 8)
    np.testing.assert_allclose(embeddings_a, embeddings_b)
    np.testing.assert_allclose(np.linalg.norm(embeddings_a, axis=1), np.ones(2))


def test_embed_document_blocks_pools_sentence_vectors_per_block() -> None:
    document = build_document_from_blocks(
        path="sample.txt",
        format_name="txt",
        raw_blocks=[
            {"text": "Alpha starts here. Alpha continues.", "kind": "paragraph"},
            {"text": "Beta finishes.", "kind": "paragraph"},
        ],
    )
    embedder = FakeHashEmbedder(dim=8)

    sentence_embeddings, block_embeddings = embed_document_blocks(
        document=document,
        embedder=embedder,
        config=SegmentationConfig(),
    )

    assert sentence_embeddings.shape == (3, 8)
    assert block_embeddings.shape == (2, 8)
    np.testing.assert_allclose(
        block_embeddings[0],
        sentence_embeddings[:2].mean(axis=0)
        / np.linalg.norm(sentence_embeddings[:2].mean(axis=0)),
    )
    np.testing.assert_allclose(
        block_embeddings[1],
        sentence_embeddings[2],
        rtol=1e-6,
        atol=1e-7,
    )


def test_embed_document_blocks_returns_zero_width_block_embeddings_for_empty_document() -> None:
    document = build_document_from_blocks(
        path="empty.txt",
        format_name="txt",
        raw_blocks=[
            {"text": "   ", "kind": "paragraph"},
            {"text": "\n\t", "kind": "paragraph"},
        ],
    )

    sentence_embeddings, block_embeddings = embed_document_blocks(
        document=document,
        embedder=FakeHashEmbedder(dim=8),
        config=SegmentationConfig(),
    )

    assert sentence_embeddings.shape == (0, 8)
    assert block_embeddings.shape == (2, 0)


def test_embed_document_blocks_keeps_zero_vector_pooling_stable() -> None:
    document = build_document_from_blocks(
        path="zeros.txt",
        format_name="txt",
        raw_blocks=[
            {"text": "Alpha starts here. Alpha continues.", "kind": "paragraph"},
            {"text": "Beta finishes.", "kind": "paragraph"},
        ],
    )

    sentence_embeddings, block_embeddings = embed_document_blocks(
        document=document,
        embedder=ZeroEmbedder(dim=8),
        config=SegmentationConfig(),
    )

    assert sentence_embeddings.shape == (3, 8)
    assert block_embeddings.shape == (2, 8)
    np.testing.assert_array_equal(sentence_embeddings, np.zeros((3, 8), dtype=np.float32))
    np.testing.assert_array_equal(block_embeddings, np.zeros((2, 8), dtype=np.float32))
