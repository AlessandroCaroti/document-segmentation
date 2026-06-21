from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from docseg.schema import Block, Document, Sentence

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def normalize_block_text(text: str, *, preserve_line_breaks: bool = False) -> str:
    if not preserve_line_breaks:
        return normalize_text(text)
    lines = [normalize_text(line) for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def estimate_tokens(text: str) -> int:
    words = re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)
    if not words:
        return 0
    return max(1, int(round(len(words) * 1.15)))


def split_sentences(text: str) -> list[str]:
    clean = normalize_text(text)
    if not clean:
        return []
    parts = _SENTENCE_SPLIT_RE.split(clean)
    return [part.strip() for part in parts if part.strip()]


def build_document_from_blocks(
    path: str,
    format_name: str,
    raw_blocks: Iterable[dict[str, Any]],
    metadata: dict[str, Any] | None = None,
) -> Document:
    blocks: list[Block] = []
    sentences: list[Sentence] = []

    for block_id, raw in enumerate(raw_blocks):
        text = normalize_block_text(
            str(raw.get("text", "")),
            preserve_line_breaks=bool(raw.get("preserve_line_breaks", False)),
        )
        sentence_texts = split_sentences(text) if text else []
        sentence_ids: list[int] = []
        for sentence_text in sentence_texts:
            sentence_id = len(sentences)
            sentence_ids.append(sentence_id)
            sentences.append(
                Sentence(id=sentence_id, text=sentence_text, block_id=block_id)
            )

        blocks.append(
            Block(
                id=block_id,
                text=text,
                kind=str(raw.get("kind", "paragraph")),
                sentence_ids=sentence_ids,
                token_count=estimate_tokens(text),
                refs=dict(raw.get("refs", {})),
                heading_path=list(raw.get("heading_path", [])),
                structural=dict(raw.get("structural", {})),
                noise_flags=list(raw.get("noise_flags", [])),
            )
        )

    warning = None if sentences else "No extractable text blocks found."
    return Document(
        path=path,
        format=format_name,
        blocks=blocks,
        sentences=sentences,
        metadata=dict(metadata or {}),
        warning=warning,
    )
