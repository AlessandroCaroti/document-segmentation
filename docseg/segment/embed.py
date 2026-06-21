from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from docseg.ingest.common import estimate_tokens
from docseg.schema import Document
from docseg.segment.config import SegmentationConfig


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray: ...


@dataclass(slots=True)
class FakeHashEmbedder:
    dim: int = 32

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        rows = [self._encode_text(text) for text in texts]
        return np.vstack(rows).astype(np.float32, copy=False)

    def _encode_text(self, text: str) -> np.ndarray:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        vector = np.resize(
            np.frombuffer(digest, dtype=np.uint8).astype(np.float32),
            self.dim,
        )
        vector -= vector.mean(dtype=np.float32)
        norm = np.linalg.norm(vector)
        if norm == 0.0:
            return np.zeros(self.dim, dtype=np.float32)
        return vector / norm


class SentenceTransformerEmbedder:
    def __init__(
        self,
        model_name: str,
        device: str = "auto",
        batch_size: int = 32,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(
            model_name,
            device=None if device == "auto" else device,
        )
        self._batch_size = batch_size

    def encode(self, texts: list[str]) -> np.ndarray:
        embeddings = self._model.encode(
            texts,
            batch_size=self._batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(embeddings, dtype=np.float32)


def _normalized_mean(vectors: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    if vectors.shape[0] == 0:
        width = vectors.shape[1] if vectors.ndim == 2 else 0
        return np.zeros(width, dtype=np.float32)

    if weights is None or float(weights.sum()) == 0.0:
        pooled = vectors.mean(axis=0, dtype=np.float32)
    else:
        pooled = np.average(vectors, axis=0, weights=weights).astype(np.float32)
    norm = np.linalg.norm(pooled)
    if norm == 0.0:
        return np.zeros_like(pooled, dtype=np.float32)
    return pooled / norm


def embed_document_blocks(
    document: Document,
    embedder: Embedder,
    config: SegmentationConfig,
) -> tuple[np.ndarray, np.ndarray]:
    sentence_embeddings = embedder.encode(
        [sentence.text for sentence in document.sentences]
    )
    if sentence_embeddings.shape[0] == 0:
        return sentence_embeddings, np.zeros(
            (len(document.blocks), 0),
            dtype=np.float32,
        )

    block_vectors: list[np.ndarray] = []
    for block in document.blocks:
        sentence_ids = block.sentence_ids
        weights = np.asarray(
            [
                max(1, estimate_tokens(document.sentences[sentence_id].text))
                for sentence_id in sentence_ids
            ],
            dtype=np.float32,
        )
        block_vectors.append(
            _normalized_mean(sentence_embeddings[sentence_ids], weights=weights)
        )

    block_embeddings = np.vstack(block_vectors).astype(np.float32, copy=False)
    return sentence_embeddings, block_embeddings
