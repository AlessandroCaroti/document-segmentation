from __future__ import annotations

import re
from pathlib import Path

from docseg.ingest.common import build_document_from_blocks, normalize_text
from docseg.schema import Document

_HEADING_STYLE_RE = re.compile(r"^heading\s+(\d+)$", re.IGNORECASE)
_LIST_STYLE_RE = re.compile(r"^list\b.*?(?:\s+(\d+))?$", re.IGNORECASE)


def style_to_heading_level(style_name: str | None) -> int | None:
    if not style_name:
        return None

    match = _HEADING_STYLE_RE.match(style_name.strip())
    if match is None:
        return None

    return int(match.group(1))


def style_to_list_level(style_name: str | None) -> int | None:
    if not style_name:
        return None

    match = _LIST_STYLE_RE.match(style_name.strip())
    if match is None:
        return None

    raw_level = match.group(1)
    return int(raw_level) if raw_level is not None else 1


def _table_text_and_shape(table: object) -> tuple[str, int, int]:
    rows = getattr(table, "rows", [])
    lines: list[str] = []
    max_columns = 0
    for row in rows:
        cells = [normalize_text(getattr(cell, "text", "")) for cell in row.cells]
        max_columns = max(max_columns, len(cells))
        if any(cells):
            lines.append(" | ".join(cells))
    return "\n".join(lines), len(lines), max_columns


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

        list_level = style_to_list_level(style_name)
        structural = {"style": style_name}
        kind = "paragraph"
        if list_level is not None:
            kind = "list"
            structural["list_level"] = list_level

        raw_blocks.append(
            {
                "text": text,
                "kind": kind,
                "refs": {},
                "heading_path": list(heading_stack),
                "structural": structural,
            }
        )

    for table_index, table in enumerate(getattr(document, "tables", [])):
        text, rows, columns = _table_text_and_shape(table)
        if not text:
            continue
        raw_blocks.append(
            {
                "text": text,
                "kind": "table",
                "refs": {},
                "heading_path": list(heading_stack),
                "structural": {
                    "table_index": table_index,
                    "rows": rows,
                    "columns": columns,
                },
                "preserve_line_breaks": True,
            }
        )

    return build_document_from_blocks(str(source), "docx", raw_blocks)
