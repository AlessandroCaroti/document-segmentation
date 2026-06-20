from __future__ import annotations

from pathlib import Path

from bs4 import BeautifulSoup
from bs4.element import NavigableString, Tag

from docseg.ingest.common import build_document_from_blocks, normalize_text
from docseg.schema import Document

_BLOCK_TAGS = {"p", "li", "td", "th", "caption"}
_HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}


def _has_structural_descendant(element: Tag) -> bool:
    return element.find(
        lambda tag: isinstance(tag, Tag)
        and tag.name is not None
        and tag.name.lower() in _BLOCK_TAGS.union(_HEADING_TAGS)
    ) is not None


def _collect_blocks(
    parent: object,
    heading_stack: list[str],
    raw_blocks: list[dict[str, object]],
) -> None:
    for element in parent.find_all(True, recursive=False):
        _collect_element(element, heading_stack, raw_blocks)


def _collect_element(
    element: Tag,
    heading_stack: list[str],
    raw_blocks: list[dict[str, object]],
) -> None:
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
        return

    if name in _BLOCK_TAGS:
        pending_text: list[str] = []
        for child in element.children:
            if isinstance(child, NavigableString):
                pending_text.append(str(child))
                continue

            if not isinstance(child, Tag):
                continue

            child_name = child.name.lower()
            if child_name in _BLOCK_TAGS or child_name in _HEADING_TAGS or _has_structural_descendant(child):
                if pending_text:
                    text = normalize_text("".join(pending_text))
                    if text:
                        raw_blocks.append(
                            {
                                "text": text,
                                "kind": "paragraph",
                                "refs": {},
                                "heading_path": list(heading_stack),
                            }
                        )
                    pending_text.clear()

                _collect_element(child, heading_stack, raw_blocks)
                continue

            pending_text.append(child.get_text(" "))

        if pending_text:
            text = normalize_text("".join(pending_text))
            if text:
                raw_blocks.append(
                    {
                        "text": text,
                        "kind": "paragraph",
                        "refs": {},
                        "heading_path": list(heading_stack),
                    }
                )
        return

    _collect_blocks(element, heading_stack, raw_blocks)


def ingest(path: str | Path) -> Document:
    source = Path(path)
    soup = BeautifulSoup(source.read_text(encoding="utf-8"), "html.parser")
    heading_stack: list[str] = []
    raw_blocks: list[dict[str, object]] = []

    _collect_blocks(soup, heading_stack, raw_blocks)

    return build_document_from_blocks(str(source), "html", raw_blocks)
