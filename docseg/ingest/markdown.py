from __future__ import annotations

from pathlib import Path

from docseg.ingest.common import build_document_from_blocks
from docseg.schema import Document
from markdown_it import MarkdownIt


def ingest(path: str | Path) -> Document:
    source = Path(path)
    tokens = MarkdownIt("commonmark").parse(source.read_text(encoding="utf-8"))
    heading_stack: list[str] = []
    raw_blocks: list[dict[str, object]] = []

    for index, token in enumerate(tokens):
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
            continue
        if token.type == "paragraph_open":
            raw_blocks.append(
                {
                    "text": tokens[index + 1].content,
                    "kind": "paragraph",
                    "refs": {},
                    "heading_path": list(heading_stack),
                }
            )

    return build_document_from_blocks(str(source), "md", raw_blocks)
