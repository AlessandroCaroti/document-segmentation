from __future__ import annotations

from pathlib import Path
from typing import Any

from docseg.ingest import dispatch
from docseg.schema import BoundaryDebug, Document, Segment, SegmentationResult
from docseg.segment.config import SegmentationConfig
from docseg.segment.embed import (
    Embedder,
    SentenceTransformerEmbedder,
    embed_document_blocks,
)
from docseg.segment.hierarchy import segment_blocks
from docseg.segment.repair import repair_spans


def _segment_text(document: Document, start: int, end: int) -> str:
    return "\n\n".join(block.text for block in document.blocks[start:end] if block.text)


def _sentence_range(document: Document, start: int, end: int) -> tuple[int, int]:
    sentence_ids = [
        sentence_id
        for block in document.blocks[start:end]
        for sentence_id in block.sentence_ids
    ]
    if not sentence_ids:
        return (0, 0)
    return (min(sentence_ids), max(sentence_ids) + 1)


def _boundary_debug(
    diagnostics: dict[str, Any],
    start: int,
) -> BoundaryDebug | None:
    raw = diagnostics.get("boundary_debug", {})
    if not isinstance(raw, dict):
        return None
    entry = raw.get(str(start))
    if not isinstance(entry, dict):
        return None
    return BoundaryDebug(
        confidence=float(entry.get("confidence", 0.0)),
        reasons=list(entry.get("reasons", [])),
        score_components=dict(entry.get("score_components", {})),
    )


def run_pipeline(
    input_file: str | Path,
    *,
    format_override: str | None = None,
    embedder: Embedder | None = None,
    labels: bool = True,
    target_min_tokens: int = 600,
    target_max_tokens: int = 1200,
) -> SegmentationResult:
    document = dispatch(input_file, format_override)
    config = SegmentationConfig(
        target_min_tokens=target_min_tokens,
        target_max_tokens=target_max_tokens,
    )
    active_embedder = embedder or SentenceTransformerEmbedder(
        config.embedding_model,
        device=config.device,
        batch_size=config.batch_size,
    )
    _, block_embeddings = embed_document_blocks(document, active_embedder, config)
    spans, diagnostics = segment_blocks(document, block_embeddings, config)
    spans = repair_spans(document, spans, config)
    diagnostics["num_final_segments"] = len(spans)

    segments: list[Segment] = []
    for segment_id, (start, end) in enumerate(spans):
        start_block = document.blocks[start]
        end_block = document.blocks[end - 1]
        segments.append(
            Segment(
                segment_id=segment_id,
                parent_region_id=0,
                text=_segment_text(document, start, end),
                sentence_range=_sentence_range(document, start, end),
                block_range=(start, end),
                token_count=sum(
                    block.token_count for block in document.blocks[start:end]
                ),
                start_ref={**start_block.refs, "heading_path": start_block.heading_path},
                end_ref=end_block.refs,
                confidence=1.0,
                boundary_before=_boundary_debug(diagnostics, start) if start > 0 else None,
            )
        )

    if labels:
        from docseg.label.topics import assign_labels

        assign_labels(segments)

    return SegmentationResult(
        source=str(input_file),
        format=document.format,
        num_sentences=document.num_sentences,
        config=config.to_dict(),
        warning=document.warning,
        diagnostics=diagnostics,
        segments=segments,
    )
