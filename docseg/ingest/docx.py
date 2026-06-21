from __future__ import annotations

import re
from collections.abc import Iterable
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


def _iter_content_items(document: object) -> Iterable[object]:
    iterator = getattr(document, "iter_inner_content", None)
    if callable(iterator):
        yield from iterator()
        return

    yield from getattr(document, "paragraphs", [])
    yield from getattr(document, "tables", [])


def _is_table(item: object) -> bool:
    return hasattr(item, "rows")


def _paragraph_block(
    paragraph: object,
    heading_stack: list[str],
) -> dict[str, object] | None:
    text = normalize_text(getattr(paragraph, "text", ""))
    if not text:
        return None

    style = getattr(paragraph, "style", None)
    style_name = style.name if style is not None else ""
    heading_level = style_to_heading_level(style_name)

    if heading_level is not None:
        heading_stack[:] = heading_stack[: heading_level - 1]
        heading_stack.append(text)
        return {
            "text": text,
            "kind": "heading",
            "refs": {},
            "heading_path": list(heading_stack),
            "structural": {
                "heading_level": heading_level,
                "style": style_name,
            },
        }

    list_level = style_to_list_level(style_name)
    structural = {"style": style_name}
    kind = "paragraph"
    if list_level is not None:
        kind = "list"
        structural["list_level"] = list_level

    return {
        "text": text,
        "kind": kind,
        "refs": {},
        "heading_path": list(heading_stack),
        "structural": structural,
    }


def ingest(path: str | Path) -> Document:
    from docx import Document as DocxDocument

    source = Path(path)
    document = DocxDocument(str(source))
    heading_stack: list[str] = []
    raw_blocks: list[dict[str, object]] = []
    table_index = 0

    for item in _iter_content_items(document):
        if _is_table(item):
            text, rows, columns = _table_text_and_shape(item)
            if text:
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
            table_index += 1
            continue

        block = _paragraph_block(item, heading_stack)
        if block is not None:
            raw_blocks.append(block)

    return build_document_from_blocks(str(source), "docx", raw_blocks)
