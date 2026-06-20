from __future__ import annotations

from pathlib import Path

from bs4 import BeautifulSoup

from docseg.ingest.common import build_document_from_blocks, normalize_text
from docseg.schema import Document

_BLOCK_TAGS = {"p", "li", "td", "th", "caption"}
_HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}


def ingest(path: str | Path) -> Document:
    source = Path(path)
    soup = BeautifulSoup(source.read_text(encoding="utf-8"), "html.parser")
    heading_stack: list[str] = []
    raw_blocks: list[dict[str, object]] = []

    for element in soup.find_all([*_HEADING_TAGS, *_BLOCK_TAGS]):
        text = normalize_text(element.get_text(" "))
        if not text:
            continue
        name = element.name.lower()
        if name in _HEADING_TAGS:
            level = int(name[1])
            heading_stack = heading_stack[: level - 1]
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
        else:
            raw_blocks.append(
                {
                    "text": text,
                    "kind": "paragraph",
                    "refs": {},
                    "heading_path": list(heading_stack),
                }
            )

    return build_document_from_blocks(str(source), "html", raw_blocks)
