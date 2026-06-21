from __future__ import annotations

from pathlib import Path

from bs4 import BeautifulSoup
from bs4.element import Comment, NavigableString, ProcessingInstruction, Tag

from docseg.ingest.common import build_document_from_blocks, normalize_text
from docseg.schema import Document

_BLOCK_TAGS = {"p", "li", "td", "th", "caption"}
_HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
_SKIP_TAGS = {"head", "script", "style", "noscript", "template"}


def _has_structural_descendant(element: Tag) -> bool:
    return element.find(
        lambda tag: isinstance(tag, Tag)
        and tag.name is not None
        and tag.name.lower() in _BLOCK_TAGS.union(_HEADING_TAGS)
    ) is not None


def _collect_children(
    parent: object,
    heading_stack: list[str],
    raw_blocks: list[dict[str, object]],
) -> None:
    pending_text: list[str] = []

    for element in parent.children:
        if isinstance(element, NavigableString):
            if isinstance(element, (Comment, ProcessingInstruction)):
                continue
            pending_text.append(str(element))
            continue

        if not isinstance(element, Tag):
            continue

        name = element.name.lower()
        if name in _SKIP_TAGS:
            continue

        if name in _HEADING_TAGS:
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
            continue

        if name in _BLOCK_TAGS or _has_structural_descendant(element):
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

            _collect_children(element, heading_stack, raw_blocks)
            continue

        pending_text.append(element.get_text(" "))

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


def ingest(path: str | Path) -> Document:
    source = Path(path)
    soup = BeautifulSoup(source.read_text(encoding="utf-8"), "html.parser")
    heading_stack: list[str] = []
    raw_blocks: list[dict[str, object]] = []
    root = soup.body or soup.html or soup

    _collect_children(root, heading_stack, raw_blocks)

    return build_document_from_blocks(str(source), "html", raw_blocks)
