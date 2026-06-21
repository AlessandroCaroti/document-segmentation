from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(slots=True)
class ScoreWeights:
    semantic: float = 1.0
    gain: float = 0.7
    structure: float = 0.8
    size: float = 0.6
    orphan: float = 1.0
    noise: float = 0.8


@dataclass(slots=True)
class SegmentationConfig:
    target_min_tokens: int = 600
    target_max_tokens: int = 1200
    min_segment_tokens: int = 120
    coarse_window_blocks: int | None = None
    fine_window_blocks: int | None = None
    coarse_min_score: float = 0.65
    fine_min_score: float = 0.45
    embedding_model: str = (
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    device: str = "auto"
    batch_size: int = 32
    weights: ScoreWeights = field(default_factory=ScoreWeights)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
