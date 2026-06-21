from __future__ import annotations

import re
from pathlib import Path

from docseg.ingest.common import build_document_from_blocks, normalize_text
from docseg.schema import Document

_HEADING_STYLE_RE = re.compile(r"^heading\s+(\d+)$", re.IGNORECASE)


def style_to_heading_level(style_name: str | None) -> int | None:
    if not style_name:
        return None

    match = _HEADING_STYLE_RE.match(style_name.strip())
    if match is None:
        return None

    return int(match.group(1))


def ingest(path: str | Path) -> Document:
    from docx import Document as DocxDocument

    source = Path(path)
    document = DocxDocument(str(source))
    heading_stack: list[str] = []
    raw_blocks: list[dict[str, object]] = []

    for paragraph in document.paragraphs:
        text = normalize_text(paragraph.text)
        if not text:
            continue

        style_name = paragraph.style.name if paragraph.style is not None else ""
        heading_level = style_to_heading_level(style_name)

        if heading_level is not None:
            heading_stack = heading_stack[: heading_level - 1]
            heading_stack.append(text)
            raw_blocks.append(
                {
                    "text": text,
                    "kind": "heading",
                    "refs": {},
                    "heading_path": list(heading_stack),
                    "structural": {
                        "heading_level": heading_level,
                        "style": style_name,
                    },
                }
            )
            continue

        raw_blocks.append(
            {
                "text": text,
                "kind": "paragraph",
                "refs": {},
                "heading_path": list(heading_stack),
                "structural": {"style": style_name},
            }
        )

    return build_document_from_blocks(str(source), "docx", raw_blocks)
