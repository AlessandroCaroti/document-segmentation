from __future__ import annotations

from pathlib import Path

from bs4 import BeautifulSoup

from docseg.ingest.common import build_document_from_blocks, normalize_text
from docseg.schema import Document

_BLOCK_TAGS = {"p", "li", "td", "th", "caption"}
_HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
_TARGET_TAGS = [*_HEADING_TAGS, *_BLOCK_TAGS]


def _has_nested_target_blocks(element: object) -> bool:
    return bool(element.find_all(_TARGET_TAGS, recursive=False))


def _collect_blocks(
    parent: object,
    heading_stack: list[str],
    raw_blocks: list[dict[str, object]],
) -> None:
    for element in parent.find_all(True, recursive=False):
        name = element.name.lower()
        if name in _HEADING_TAGS:
            text = normalize_text(element.get_text(" "))
            if text:
                level = int(name[1])
                heading_stack[:] = heading_stack[: level - 1]
                heading_stack.append(text)
                raw_blocks.append(
                    {
                        "text": text,
                        "kind": "heading",
                        "refs": {},
                        "heading_path": list(heading_stack),
                        "structural": {"heading_level": level},
                    }
                )
        elif name in _BLOCK_TAGS:
            if _has_nested_target_blocks(element):
                _collect_blocks(element, heading_stack, raw_blocks)
                continue

            text = normalize_text(element.get_text(" "))
            if text:
                raw_blocks.append(
                    {
                        "text": text,
                        "kind": "paragraph",
                        "refs": {},
                        "heading_path": list(heading_stack),
                    }
                )

        _collect_blocks(element, heading_stack, raw_blocks)


def ingest(path: str | Path) -> Document:
    source = Path(path)
    soup = BeautifulSoup(source.read_text(encoding="utf-8"), "html.parser")
    heading_stack: list[str] = []
    raw_blocks: list[dict[str, object]] = []

    _collect_blocks(soup, heading_stack, raw_blocks)

    return build_document_from_blocks(str(source), "html", raw_blocks)
