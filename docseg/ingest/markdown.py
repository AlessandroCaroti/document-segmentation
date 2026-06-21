from __future__ import annotations

from pathlib import Path

from docseg.ingest.common import build_document_from_blocks
from docseg.schema import Document
from markdown_it import MarkdownIt


def ingest(path: str | Path) -> Document:
    source = Path(path)
    tokens = MarkdownIt("commonmark").enable("table").parse(
        source.read_text(encoding="utf-8")
    )
    heading_stack: list[str] = []
    raw_blocks: list[dict[str, object]] = []
    list_depth = 0
    index = 0

    while index < len(tokens):
        token = tokens[index]
        if token.type == "heading_open":
            level = int(token.tag[1])
            title = tokens[index + 1].content
            heading_stack = heading_stack[: level - 1]
            heading_stack.append(title)
            raw_blocks.append(
                {
                    "text": title,
                    "kind": "heading",
                    "refs": {},
                    "heading_path": list(heading_stack),
                    "structural": {"heading_level": level},
                }
            )
            index += 3
            continue
        if token.type in {"bullet_list_open", "ordered_list_open"}:
            list_depth += 1
            index += 1
            continue
        if token.type in {"bullet_list_close", "ordered_list_close"}:
            list_depth = max(0, list_depth - 1)
            index += 1
            continue
        if token.type == "fence":
            raw_blocks.append(
                {
                    "text": token.content,
                    "kind": "code",
                    "refs": {},
                    "heading_path": list(heading_stack),
                    "structural": {"language": token.info.strip()},
                    "preserve_line_breaks": True,
                }
            )
            index += 1
            continue
        if token.type == "table_open":
            rows: list[str] = []
            index += 1
            while index < len(tokens) and tokens[index].type != "table_close":
                if tokens[index].type == "tr_open":
                    cells: list[str] = []
                    index += 1
                    while index < len(tokens) and tokens[index].type != "tr_close":
                        if tokens[index].type == "inline":
                            cells.append(tokens[index].content)
                        index += 1
                    rows.append(" | ".join(cells))
                index += 1
            raw_blocks.append(
                {
                    "text": "\n".join(rows),
                    "kind": "table",
                    "refs": {},
                    "heading_path": list(heading_stack),
                    "structural": {"rows": len(rows)},
                    "preserve_line_breaks": True,
                }
            )
            index += 1
            continue
        if token.type == "paragraph_open":
            raw_blocks.append(
                {
                    "text": tokens[index + 1].content,
                    "kind": "list" if list_depth else "paragraph",
                    "refs": {},
                    "heading_path": list(heading_stack),
                    "structural": {"list_level": list_depth} if list_depth else {},
                }
            )
            index += 3
            continue
        index += 1

    return build_document_from_blocks(str(source), "md", raw_blocks)
