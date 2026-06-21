from __future__ import annotations

from pathlib import Path
from typing import Any

from docseg.ingest.common import build_document_from_blocks, normalize_text
from docseg.schema import Document


def raw_slide_blocks_to_document(
    path: str, raw_blocks: list[dict[str, object]]
) -> Document:
    return build_document_from_blocks(path, "pptx", raw_blocks)


def ingest(path: str | Path) -> Document:
    from pptx import Presentation

    source = Path(path)
    presentation = Presentation(str(source))
    raw_blocks: list[dict[str, Any]] = []

    for slide_index, slide in enumerate(presentation.slides, start=1):
        title_shape = slide.shapes.title
        title_text = ""

        if title_shape is not None and title_shape.has_text_frame:
            title_text = normalize_text(title_shape.text)

        if title_text:
            for shape_index, shape in enumerate(slide.shapes):
                if shape is not title_shape:
                    continue
                raw_blocks.append(
                    {
                        "text": title_text,
                        "kind": "heading",
                        "refs": {"slide": slide_index},
                        "heading_path": [title_text],
                        "structural": {"shape_index": shape_index},
                    }
                )
                break

        for shape_index, shape in enumerate(slide.shapes):
            if not shape.has_text_frame:
                continue

            text = normalize_text(shape.text)
            if not text:
                continue

            if shape is title_shape and title_text:
                continue

            raw_blocks.append(
                {
                    "text": text,
                    "kind": "paragraph",
                    "refs": {"slide": slide_index},
                    "heading_path": [title_text] if title_text else [],
                    "structural": {"shape_index": shape_index},
                }
            )

    return raw_slide_blocks_to_document(str(source), raw_blocks)
