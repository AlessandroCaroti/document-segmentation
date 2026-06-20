from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path

try:
    from bs4 import BeautifulSoup
except ModuleNotFoundError:  # pragma: no cover - exercised when bs4 is unavailable.
    BeautifulSoup = None

from docseg.ingest.common import build_document_from_blocks, normalize_text
from docseg.schema import Document

_BLOCK_TAGS = {"p", "li", "td", "th", "caption"}
_HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}


class _FallbackHTMLBlockParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.blocks: list[tuple[str, str]] = []
        self._current_tag: str | None = None
        self._text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        name = tag.lower()
        if name in _HEADING_TAGS or name in _BLOCK_TAGS:
            self._current_tag = name
            self._text_parts = []

    def handle_data(self, data: str) -> None:
        if self._current_tag is not None:
            self._text_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        name = tag.lower()
        if self._current_tag == name:
            self.blocks.append((name, "".join(self._text_parts)))
            self._current_tag = None
            self._text_parts = []


def _iter_blocks(source: Path) -> list[tuple[str, str]]:
    text = source.read_text(encoding="utf-8")
    if BeautifulSoup is not None:
        soup = BeautifulSoup(text, "html.parser")
        return [
            (element.name.lower(), normalize_text(element.get_text(" ")))
            for element in soup.find_all([*_HEADING_TAGS, *_BLOCK_TAGS])
        ]

    parser = _FallbackHTMLBlockParser()
    parser.feed(text)
    return [(name, normalize_text(content)) for name, content in parser.blocks]


def ingest(path: str | Path) -> Document:
    source = Path(path)
    heading_stack: list[str] = []
    raw_blocks: list[dict[str, object]] = []

    for name, text in _iter_blocks(source):
        if not text:
            continue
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
