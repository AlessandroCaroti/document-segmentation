from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class Sentence:
    id: int
    text: str
    block_id: int
    start_char: int | None = None
    end_char: int | None = None


@dataclass(slots=True)
class Block:
    id: int
    text: str
    kind: str
    sentence_ids: list[int]
    token_count: int
    refs: dict[str, Any] = field(default_factory=dict)
    heading_path: list[str] = field(default_factory=list)
    structural: dict[str, Any] = field(default_factory=dict)
    noise_flags: list[str] = field(default_factory=list)


@dataclass(slots=True)
class Document:
    path: str
    format: str
    blocks: list[Block]
    sentences: list[Sentence]
    metadata: dict[str, Any] = field(default_factory=dict)
    warning: str | None = None

    @property
    def num_sentences(self) -> int:
        return len(self.sentences)

    @property
    def total_tokens(self) -> int:
        return sum(block.token_count for block in self.blocks)


@dataclass(slots=True)
class BoundaryDebug:
    confidence: float
    reasons: list[str]
    score_components: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class Segment:
    segment_id: int
    parent_region_id: int
    text: str
    sentence_range: tuple[int, int]
    block_range: tuple[int, int]
    token_count: int
    start_ref: dict[str, Any]
    end_ref: dict[str, Any]
    confidence: float
    boundary_before: BoundaryDebug | None = None
    topic_id: int | None = None
    topic_label: str | None = None
    topic_keywords: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["sentence_range"] = list(self.sentence_range)
        payload["block_range"] = list(self.block_range)
        if self.boundary_before is not None:
            payload["boundary_before"] = self.boundary_before.to_dict()
        return payload


@dataclass(slots=True)
class SegmentationResult:
    source: str
    format: str
    num_sentences: int
    config: dict[str, Any]
    warning: str | None
    diagnostics: dict[str, Any]
    segments: list[Segment]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "format": self.format,
            "num_sentences": self.num_sentences,
            "config": self.config,
            "warning": self.warning,
            "diagnostics": self.diagnostics,
            "segments": [segment.to_dict() for segment in self.segments],
        }
