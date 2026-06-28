from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from docseg.ingest.common import build_document_from_blocks, normalize_text
from docseg.schema import Document


def raw_pdf_blocks_to_document(
    path: str, raw_blocks: list[dict[str, object]]
) -> Document:
    return build_document_from_blocks(path, "pdf", raw_blocks)


def _bbox_tuple(value: object) -> tuple[float, float, float, float] | None:
    if value is None:
        return None
    try:
        bbox = tuple(float(item) for item in value)
    except TypeError:
        return None
    if len(bbox) != 4:
        return None
    return bbox


def _font_sizes(item: object, char_type: type[object]) -> list[float]:
    if isinstance(item, char_type) and hasattr(item, "size"):
        return [float(getattr(item, "size"))]
    if isinstance(item, (str, bytes)) or not isinstance(item, Iterable):
        return []
    sizes: list[float] = []
    for child in item:
        sizes.extend(_font_sizes(child, char_type))
    return sizes


def _iter_container_lines(element: object) -> list[object]:
    if isinstance(element, (str, bytes)) or not isinstance(element, Iterable):
        return []
    return list(element)


def _line_text(line: object) -> str:
    get_text = getattr(line, "get_text", None)
    if callable(get_text):
        return normalize_text(str(get_text()))
    if isinstance(line, Iterable) and not isinstance(line, (str, bytes)):
        parts: list[str] = []
        for child in line:
            child_get_text = getattr(child, "get_text", None)
            if callable(child_get_text):
                parts.append(str(child_get_text()))
        return normalize_text("".join(parts))
    return ""


def _fallback_block(element: object, page_number: int) -> dict[str, object] | None:
    get_text = getattr(element, "get_text", None)
    if not callable(get_text):
        return None
    text = normalize_text(str(get_text()))
    if not text:
        return None
    structural: dict[str, object] = {}
    bbox = _bbox_tuple(getattr(element, "bbox", None))
    if bbox is not None:
        structural["bbox"] = bbox
    return {
        "text": text,
        "kind": "paragraph",
        "refs": {"page": page_number},
        "heading_path": [],
        "structural": structural,
    }


def ingest(path: str | Path) -> Document:
    from pdfminer.high_level import extract_pages
    from pdfminer.layout import LTTextContainer

    try:
        from pdfminer.layout import LTChar
    except ImportError:
        LTChar = type("_MissingLTChar", (), {})

    source = Path(path)
    records: list[dict[str, object]] = []
    all_font_sizes: list[float] = []

    for page_number, page_layout in enumerate(extract_pages(str(source)), start=1):
        for element in page_layout:
            if not isinstance(element, LTTextContainer):
                continue

            lines = _iter_container_lines(element)
            line_records: list[dict[str, object]] = []
            for line in lines:
                text = _line_text(line)
                if not text:
                    continue
                sizes = _font_sizes(line, LTChar)
                all_font_sizes.extend(sizes)
                structural: dict[str, object] = {}
                bbox = _bbox_tuple(getattr(line, "bbox", getattr(element, "bbox", None)))
                if bbox is not None:
                    structural["bbox"] = bbox
                if sizes:
                    structural["font_size"] = max(sizes)
                line_records.append(
                    {
                        "text": text,
                        "kind": "paragraph",
                        "refs": {"page": page_number},
                        "heading_path": [],
                        "structural": structural,
                    }
                )

            if line_records:
                records.extend(line_records)
                continue

            fallback = _fallback_block(element, page_number)
            if fallback is not None:
                records.append(fallback)

    average_size = (
        sum(all_font_sizes) / len(all_font_sizes) if all_font_sizes else None
    )
    heading_threshold = average_size * 1.2 if average_size is not None else None
    heading_path: list[str] = []
    raw_blocks: list[dict[str, object]] = []

    for record in records:
        structural = dict(record.get("structural", {}))
        text = str(record["text"])
        font_size = structural.get("font_size")
        is_heading = (
            heading_threshold is not None
            and isinstance(font_size, float)
            and font_size >= heading_threshold
            and len(text) < 150
        )
        if heading_threshold is not None and font_size is not None:
            structural["heading_threshold"] = heading_threshold
        if is_heading:
            heading_path = [text]

        raw_blocks.append(
            {
                "text": text,
                "kind": "heading" if is_heading else str(record.get("kind", "paragraph")),
                "refs": dict(record.get("refs", {})),
                "heading_path": list(heading_path),
                "structural": structural,
            }
        )

    return raw_pdf_blocks_to_document(str(source), raw_blocks)
