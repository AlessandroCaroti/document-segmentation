from __future__ import annotations

from pathlib import Path
from typing import Any

from docseg.ingest.common import build_document_from_blocks, normalize_text
from docseg.schema import Document


def raw_pdf_blocks_to_document(
    path: str, raw_blocks: list[dict[str, object]]
) -> Document:
    return build_document_from_blocks(path, "pdf", raw_blocks)


def ingest(path: str | Path) -> Document:
    from pdfminer.high_level import extract_pages
    from pdfminer.layout import LTTextContainer

    source = Path(path)
    raw_blocks: list[dict[str, Any]] = []

    for page_number, page_layout in enumerate(extract_pages(str(source)), start=1):
        for element in page_layout:
            if not isinstance(element, LTTextContainer):
                continue

            text = normalize_text(element.get_text())
            if not text:
                continue

            raw_blocks.append(
                {
                    "text": text,
                    "kind": "paragraph",
                    "refs": {"page": page_number},
                    "heading_path": [],
                    "structural": {
                        "bbox": tuple(float(value) for value in element.bbox)
                    },
                }
            )

    return raw_pdf_blocks_to_document(str(source), raw_blocks)
