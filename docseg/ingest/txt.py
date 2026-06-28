from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from docseg.ingest.common import build_document_from_blocks
from docseg.schema import Document

_NUMBERED_HEADING_RE = re.compile(
    r"^(?P<number>(?:\d+(?:\.\d+)*\.?|[A-Z][.)]?))\s+(?P<title>.+?)\s*$"
)
_LIST_ITEM_RE = re.compile(r"^(?P<marker>[-*+])\s+(?P<text>.+?)\s*$")


def _heading_level(number: str) -> int:
    normalized = number.rstrip(".")
    return normalized.count(".") + 1


def _block(
    text: str,
    kind: str,
    line_start: int,
    line_end: int,
    heading_stack: list[str],
    structural: dict[str, Any] | None = None,
    *,
    preserve_line_breaks: bool = False,
) -> dict[str, object]:
    block: dict[str, object] = {
        "text": text,
        "kind": kind,
        "refs": {"line_start": line_start, "line_end": line_end},
        "heading_path": list(heading_stack),
        "structural": dict(structural or {}),
    }
    if preserve_line_breaks:
        block["preserve_line_breaks"] = True
    return block


def ingest(path: str | Path) -> Document:
    source = Path(path)
    text = source.read_text(encoding="utf-8")
    lines = text.splitlines()
    raw_blocks: list[dict[str, object]] = []
    heading_stack: list[str] = []
    paragraph_lines: list[str] = []
    paragraph_start_line: int | None = None
    in_code_fence = False
    code_start_line: int | None = None
    code_lines: list[str] = []

    def flush_paragraph(end_line: int) -> None:
        nonlocal paragraph_lines, paragraph_start_line
        if paragraph_start_line is None:
            paragraph_lines = []
            return
        paragraph_text = "\n".join(paragraph_lines).strip()
        if paragraph_text:
            raw_blocks.append(
                _block(
                    paragraph_text,
                    "paragraph",
                    paragraph_start_line,
                    end_line,
                    heading_stack,
                )
            )
        paragraph_lines = []
        paragraph_start_line = None

    def emit_heading(match: re.Match[str], line_number: int, source_line: str) -> None:
        number = match.group("number")
        title = match.group("title")
        level = _heading_level(number)
        heading_stack[:] = heading_stack[: level - 1]
        heading_stack.append(title)
        raw_blocks.append(
            _block(
                source_line,
                "heading",
                line_number,
                line_number,
                heading_stack,
                {"heading_level": level, "numbered_heading": True},
            )
        )

    def emit_list_item(match: re.Match[str], line_number: int) -> None:
        raw_blocks.append(
            _block(
                match.group("text"),
                "list",
                line_number,
                line_number,
                heading_stack,
            )
        )

    def emit_code_block(end_line: int) -> None:
        nonlocal in_code_fence, code_start_line, code_lines
        if code_start_line is not None:
            raw_blocks.append(
                _block(
                    "\n".join(code_lines),
                    "code",
                    code_start_line,
                    end_line,
                    heading_stack,
                    preserve_line_breaks=True,
                )
            )
        in_code_fence = False
        code_start_line = None
        code_lines = []

    for line_number, line in enumerate(lines, start=1):
        stripped = line.strip()
        if in_code_fence:
            if stripped.startswith("```"):
                emit_code_block(line_number)
            else:
                code_lines.append(line)
            continue

        if not stripped:
            flush_paragraph(line_number - 1)
            continue

        if stripped.startswith("```"):
            flush_paragraph(line_number - 1)
            in_code_fence = True
            code_start_line = line_number
            code_lines = []
            continue

        heading_match = _NUMBERED_HEADING_RE.match(stripped)
        if heading_match is not None:
            flush_paragraph(line_number - 1)
            emit_heading(heading_match, line_number, stripped)
            continue

        list_item_match = _LIST_ITEM_RE.match(stripped)
        if list_item_match is not None:
            flush_paragraph(line_number - 1)
            emit_list_item(list_item_match, line_number)
            continue

        if paragraph_start_line is None:
            paragraph_start_line = line_number
        paragraph_lines.append(stripped)

    flush_paragraph(len(lines))
    if in_code_fence:
        emit_code_block(len(lines))

    return build_document_from_blocks(str(source), "txt", raw_blocks)
