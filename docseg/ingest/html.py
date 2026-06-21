from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from bs4 import BeautifulSoup
from bs4.element import Comment, NavigableString, ProcessingInstruction, Tag

from docseg.ingest.common import build_document_from_blocks, normalize_text
from docseg.schema import Document

_BLOCK_TAGS = {"p", "li", "td", "th", "caption"}
_HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
_SKIP_TAGS = {"head", "script", "style", "noscript", "template"}
_TABLE_CELL_TAGS = {"td", "th"}


def _has_structural_descendant(element: Tag) -> bool:
    return element.find(
        lambda tag: isinstance(tag, Tag)
        and tag.name is not None
        and tag.name.lower() in _BLOCK_TAGS.union(_HEADING_TAGS, {"table", "ul", "ol"})
    ) is not None


def _kind_for_tag(tag_name: str | None) -> str:
    if tag_name == "li":
        return "list"
    if tag_name in _TABLE_CELL_TAGS:
        return "table_cell"
    if tag_name == "caption":
        return "caption"
    return "paragraph"


def _structural_for_tag(
    tag_name: str | None,
    ancestors: Sequence[str],
    extra: dict[str, object] | None = None,
) -> dict[str, object]:
    structural = dict(extra or {})
    if tag_name is not None:
        structural = {
            "html_tag": tag_name,
            "html_ancestors": list(ancestors),
            **structural,
        }
    return structural


def _append_text_block(
    raw_blocks: list[dict[str, object]],
    text: str,
    heading_stack: list[str],
    tag_name: str | None,
    ancestors: Sequence[str],
    *,
    kind: str | None = None,
    structural: dict[str, object] | None = None,
    preserve_line_breaks: bool = False,
) -> None:
    clean = normalize_text(text)
    if not clean:
        return
    block: dict[str, object] = {
        "text": clean,
        "kind": kind or _kind_for_tag(tag_name),
        "refs": {},
        "heading_path": list(heading_stack),
        "structural": _structural_for_tag(tag_name, ancestors, structural),
    }
    if preserve_line_breaks:
        block["text"] = text
        block["preserve_line_breaks"] = True
    raw_blocks.append(block)


def _flush_pending(
    pending_text: list[str],
    raw_blocks: list[dict[str, object]],
    heading_stack: list[str],
    tag_name: str | None,
    ancestors: Sequence[str],
) -> None:
    if not pending_text:
        return
    _append_text_block(
        raw_blocks,
        "".join(pending_text),
        heading_stack,
        tag_name,
        ancestors,
    )
    pending_text.clear()


def _collect_table_text(table: Tag) -> tuple[str, int, int]:
    lines: list[str] = []
    max_columns = 0
    for row in table.find_all("tr"):
        cells = [
            normalize_text(cell.get_text(" "))
            for cell in row.find_all(["th", "td"], recursive=False)
        ]
        max_columns = max(max_columns, len(cells))
        if any(cells):
            lines.append(" | ".join(cells))
    return "\n".join(lines), len(lines), max_columns


def _append_table_blocks(
    table: Tag,
    heading_stack: list[str],
    raw_blocks: list[dict[str, object]],
    ancestors: Sequence[str],
) -> None:
    for caption in table.find_all("caption", recursive=False):
        _append_text_block(
            raw_blocks,
            caption.get_text(" "),
            heading_stack,
            "caption",
            [*ancestors, "table"],
        )

    text, rows, columns = _collect_table_text(table)
    _append_text_block(
        raw_blocks,
        text,
        heading_stack,
        "table",
        ancestors,
        kind="table",
        structural={"rows": rows, "columns": columns},
        preserve_line_breaks=True,
    )


def _collect_children(
    parent: object,
    heading_stack: list[str],
    raw_blocks: list[dict[str, object]],
    current_tag: str | None = None,
    ancestors: Sequence[str] = (),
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
            _flush_pending(
                pending_text,
                raw_blocks,
                heading_stack,
                current_tag,
                ancestors,
            )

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

        if name == "table":
            _flush_pending(
                pending_text,
                raw_blocks,
                heading_stack,
                current_tag,
                ancestors,
            )
            _append_table_blocks(element, heading_stack, raw_blocks, ancestors)
            continue

        if name in _BLOCK_TAGS or _has_structural_descendant(element):
            _flush_pending(
                pending_text,
                raw_blocks,
                heading_stack,
                current_tag,
                ancestors,
            )

            next_ancestors = [*ancestors]
            if current_tag is not None:
                next_ancestors.append(current_tag)
            if name in _BLOCK_TAGS and not _has_structural_descendant(element):
                _append_text_block(
                    raw_blocks,
                    element.get_text(" "),
                    heading_stack,
                    name,
                    next_ancestors,
                )
            else:
                _collect_children(
                    element,
                    heading_stack,
                    raw_blocks,
                    name,
                    next_ancestors,
                )
            continue

        pending_text.append(element.get_text(" "))

    _flush_pending(
        pending_text,
        raw_blocks,
        heading_stack,
        current_tag,
        ancestors,
    )


def ingest(path: str | Path) -> Document:
    source = Path(path)
    soup = BeautifulSoup(source.read_text(encoding="utf-8"), "html.parser")
    heading_stack: list[str] = []
    raw_blocks: list[dict[str, object]] = []
    root = soup.body or soup.html or soup

    _collect_children(root, heading_stack, raw_blocks)

    return build_document_from_blocks(str(source), "html", raw_blocks)
