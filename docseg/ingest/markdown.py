from __future__ import annotations

from pathlib import Path

from docseg.ingest.common import build_document_from_blocks
from docseg.schema import Document


def ingest(path: str | Path) -> Document:
    source = Path(path)
    heading_stack: list[str] = []
    raw_blocks: list[dict[str, object]] = []
    paragraph_lines: list[str] = []

    def flush_paragraph() -> None:
        if paragraph_lines:
            raw_blocks.append(
                {
                    "text": " ".join(paragraph_lines),
                    "kind": "paragraph",
                    "refs": {},
                    "heading_path": list(heading_stack),
                }
            )
            paragraph_lines.clear()

    for line in source.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            flush_paragraph()
            continue
        if stripped.startswith("#"):
            flush_paragraph()
            level = len(stripped) - len(stripped.lstrip("#"))
            title = stripped[level:].strip()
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
        paragraph_lines.append(stripped)

    flush_paragraph()
    return build_document_from_blocks(str(source), "md", raw_blocks)
