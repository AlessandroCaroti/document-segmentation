from __future__ import annotations

from pathlib import Path
from typing import Any

from docseg.ingest.common import build_document_from_blocks, normalize_text
from docseg.schema import Document


def raw_slide_blocks_to_document(
    path: str, raw_blocks: list[dict[str, object]]
) -> Document:
    return build_document_from_blocks(path, "pptx", raw_blocks)


def _shape_text(shape: object | None) -> str:
    if shape is None or not getattr(shape, "has_text_frame", False):
        return ""
    return normalize_text(str(getattr(shape, "text", "")))


def _is_title_placeholder(shape: object) -> bool:
    if not getattr(shape, "is_placeholder", False):
        return False
    try:
        placeholder = getattr(shape, "placeholder_format")
    except (AttributeError, ValueError):
        return False
    return getattr(placeholder, "idx", None) == 0


def _find_title_shape(slide: object) -> object | None:
    shapes = getattr(slide, "shapes")
    title_shape = getattr(shapes, "title", None)
    if title_shape is not None and _shape_text(title_shape):
        return title_shape
    for shape in shapes:
        if _is_title_placeholder(shape) and _shape_text(shape):
            return shape
    return None


def ingest(path: str | Path) -> Document:
    from pptx import Presentation

    source = Path(path)
    presentation = Presentation(str(source))
    raw_blocks: list[dict[str, Any]] = []

    for slide_index, slide in enumerate(presentation.slides, start=1):
        title_shape = _find_title_shape(slide)
        title_text = _shape_text(title_shape)

        if title_shape is not None and title_text:
            for shape_index, shape in enumerate(slide.shapes):
                if shape is not title_shape:
                    continue
                raw_blocks.append(
                    {
                        "text": title_text,
                        "kind": "heading",
                        "refs": {"slide": slide_index},
                        "heading_path": [title_text],
                        "structural": {
                            "shape_index": shape_index,
                            "is_slide_title": True,
                        },
                    }
                )
                break

        for shape_index, shape in enumerate(slide.shapes):
            if shape is title_shape and title_text:
                continue

            text = _shape_text(shape)
            if not text:
                continue

            raw_blocks.append(
                {
                    "text": text,
                    "kind": "paragraph",
                    "refs": {"slide": slide_index},
                    "heading_path": [title_text] if title_text else [],
                    "structural": {
                        "shape_index": shape_index,
                        "is_slide_title": False,
                    },
                }
            )

    return raw_slide_blocks_to_document(str(source), raw_blocks)
