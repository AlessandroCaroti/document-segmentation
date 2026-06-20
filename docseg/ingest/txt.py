from __future__ import annotations

import re
from pathlib import Path

from docseg.ingest.common import build_document_from_blocks
from docseg.schema import Document


def ingest(path: str | Path) -> Document:
    source = Path(path)
    text = source.read_text(encoding="utf-8")
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n+", text) if part.strip()]
    raw_blocks = [
        {"text": paragraph, "kind": "paragraph", "refs": {}, "heading_path": []}
        for paragraph in paragraphs
    ]
    return build_document_from_blocks(str(source), "txt", raw_blocks)
