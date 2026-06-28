# Ingestion Improvements Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Improve TXT, PDF, and PPTX ingestion by porting the useful structural extraction ideas from `study-pipeline` without adding dependencies or changing the public schema.

**Architecture:** Keep the existing `Document -> Block[] -> Sentence[]` contract and improve only format-specific block emission. TXT becomes a line scanner, PDF adds font-size heading hints on top of `pdfminer.six`, and PPTX adds a placeholder-title fallback while retaining `slide.shapes.title`.

**Tech Stack:** Python 3.11+, dataclasses already in `docseg.schema`, `pdfminer.six`, `python-pptx`, pytest, monkeypatched fake library modules for ingestion tests.

---

## File Structure

- Modify `docseg/ingest/txt.py`: replace blank-line-only parsing with a deterministic line scanner for numbered headings, bullet lists, fenced code blocks, line refs, and heading paths.
- Modify `docseg/ingest/pdf.py`: keep `pdfminer.six`, add helpers to inspect iterable text-container lines and `LTChar` font sizes, then emit heading or paragraph blocks with page refs and bbox metadata.
- Modify `docseg/ingest/pptx.py`: add safe helper functions for title placeholder detection and shape text extraction, then mark title/body blocks with `is_slide_title`.
- Modify `tests/ingest/test_txt_markdown_html.py`: add TXT coverage near the existing TXT test.
- Modify `tests/ingest/test_office_pdf_ingestion.py`: add PDF font-size heading coverage, update PPTX title metadata expectations, and add PPTX placeholder fallback coverage.

No package metadata changes are needed because the plan keeps the current dependency set.

---

### Task 1: TXT Line-Structure Ingestion

**Files:**
- Modify: `tests/ingest/test_txt_markdown_html.py`
- Modify: `docseg/ingest/txt.py`

- [x] **Step 1: Write the failing TXT structure test**

Append this test immediately after `test_txt_ingestion_groups_blank_line_paragraphs` in `tests/ingest/test_txt_markdown_html.py`:

```python
def test_txt_ingestion_detects_headings_lists_code_and_line_refs(
    tmp_path: Path,
) -> None:
    path = tmp_path / "structured.txt"
    path.write_text(
        "1. Overview\n"
        "Intro starts.\n"
        "Intro continues.\n"
        "- first point\n"
        "```python\n"
        "print('hello')\n"
        "```\n"
        "1.1 Details\n"
        "Detail body.\n",
        encoding="utf-8",
    )

    document = dispatch(path)

    assert [block.kind for block in document.blocks] == [
        "heading",
        "paragraph",
        "list",
        "code",
        "heading",
        "paragraph",
    ]
    assert [block.text for block in document.blocks] == [
        "1. Overview",
        "Intro starts. Intro continues.",
        "first point",
        "print('hello')",
        "1.1 Details",
        "Detail body.",
    ]
    assert [block.heading_path for block in document.blocks] == [
        ["Overview"],
        ["Overview"],
        ["Overview"],
        ["Overview"],
        ["Overview", "Details"],
        ["Overview", "Details"],
    ]
    assert document.blocks[0].structural == {
        "heading_level": 1,
        "numbered_heading": True,
    }
    assert document.blocks[4].structural == {
        "heading_level": 2,
        "numbered_heading": True,
    }
    assert document.blocks[1].refs == {"line_start": 2, "line_end": 3}
    assert document.blocks[2].refs == {"line_start": 4, "line_end": 4}
    assert document.blocks[3].refs == {"line_start": 5, "line_end": 7}
```

- [x] **Step 2: Run the TXT test to verify it fails**

Run:

```powershell
python -m pytest tests/ingest/test_txt_markdown_html.py::test_txt_ingestion_detects_headings_lists_code_and_line_refs -v
```

Expected: FAIL because current TXT ingestion emits blank-line paragraphs only and does not classify headings, lists, code, or line refs.

- [x] **Step 3: Replace TXT ingestion with a line scanner**

Replace the full contents of `docseg/ingest/txt.py` with:

```python
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from docseg.ingest.common import build_document_from_blocks
from docseg.schema import Document

_NUMBERED_HEADING_RE = re.compile(
    r"^(?P<number>(?:\d+(?:\.\d+)*|[A-Z]))(?:[.)]\s+|\s+)(?P<title>.+?)\s*$"
)
_LIST_ITEM_RE = re.compile(r"^(?P<marker>[-*+])\s+(?P<text>.+?)\s*$")


def _heading_level(number: str) -> int:
    return number.count(".") + 1


def _block(
    text: str,
    kind: str,
    line_start: int,
    line_end: int,
    heading_stack: list[str],
    structural: dict[str, Any] | None = None,
    *,
    preserve_line_breaks: bool = False,
) -> dict[str, object]:
    block: dict[str, object] = {
        "text": text,
        "kind": kind,
        "refs": {"line_start": line_start, "line_end": line_end},
        "heading_path": list(heading_stack),
        "structural": dict(structural or {}),
    }
    if preserve_line_breaks:
        block["preserve_line_breaks"] = True
    return block


def ingest(path: str | Path) -> Document:
    source = Path(path)
    text = source.read_text(encoding="utf-8")
    lines = text.splitlines()
    raw_blocks: list[dict[str, object]] = []
    heading_stack: list[str] = []
    paragraph_lines: list[str] = []
    paragraph_start_line: int | None = None
    in_code_fence = False
    code_start_line: int | None = None
    code_lines: list[str] = []

    def flush_paragraph(end_line: int) -> None:
        nonlocal paragraph_lines, paragraph_start_line
        if paragraph_start_line is None:
            paragraph_lines = []
            return
        paragraph_text = "\n".join(paragraph_lines).strip()
        if paragraph_text:
            raw_blocks.append(
                _block(
                    paragraph_text,
                    "paragraph",
                    paragraph_start_line,
                    end_line,
                    heading_stack,
                )
            )
        paragraph_lines = []
        paragraph_start_line = None

    def emit_heading(match: re.Match[str], line_number: int, source_line: str) -> None:
        number = match.group("number")
        title = match.group("title")
        level = _heading_level(number)
        heading_stack[:] = heading_stack[: level - 1]
        heading_stack.append(title)
        raw_blocks.append(
            _block(
                source_line,
                "heading",
                line_number,
                line_number,
                heading_stack,
                {"heading_level": level, "numbered_heading": True},
            )
        )

    def emit_list_item(match: re.Match[str], line_number: int) -> None:
        raw_blocks.append(
            _block(
                match.group("text"),
                "list",
                line_number,
                line_number,
                heading_stack,
            )
        )

    def emit_code_block(end_line: int) -> None:
        nonlocal in_code_fence, code_start_line, code_lines
        if code_start_line is not None:
            raw_blocks.append(
                _block(
                    "\n".join(code_lines),
                    "code",
                    code_start_line,
                    end_line,
                    heading_stack,
                    preserve_line_breaks=True,
                )
            )
        in_code_fence = False
        code_start_line = None
        code_lines = []

    for line_number, line in enumerate(lines, start=1):
        stripped = line.strip()
        if in_code_fence:
            if stripped.startswith("```"):
                emit_code_block(line_number)
            else:
                code_lines.append(line)
            continue

        if not stripped:
            flush_paragraph(line_number - 1)
            continue

        if stripped.startswith("```"):
            flush_paragraph(line_number - 1)
            in_code_fence = True
            code_start_line = line_number
            code_lines = []
            continue

        heading_match = _NUMBERED_HEADING_RE.match(stripped)
        if heading_match is not None:
            flush_paragraph(line_number - 1)
            emit_heading(heading_match, line_number, stripped)
            continue

        list_item_match = _LIST_ITEM_RE.match(stripped)
        if list_item_match is not None:
            flush_paragraph(line_number - 1)
            emit_list_item(list_item_match, line_number)
            continue

        if paragraph_start_line is None:
            paragraph_start_line = line_number
        paragraph_lines.append(stripped)

    flush_paragraph(len(lines))
    if in_code_fence:
        emit_code_block(len(lines))

    return build_document_from_blocks(str(source), "txt", raw_blocks)
```

- [x] **Step 4: Run TXT ingestion tests**

Run:

```powershell
python -m pytest tests/ingest/test_txt_markdown_html.py::test_txt_ingestion_groups_blank_line_paragraphs tests/ingest/test_txt_markdown_html.py::test_txt_ingestion_detects_headings_lists_code_and_line_refs -v
```

Expected: PASS for both tests.

- [x] **Step 5: Commit TXT ingestion**

Run:

```powershell
git add docseg/ingest/txt.py tests/ingest/test_txt_markdown_html.py
git commit -m "Improve TXT ingestion structure"
```

Expected: commit succeeds with only TXT ingestion and TXT test changes.

---

### Task 2: PDF Font-Size Heading Hints

**Files:**
- Modify: `tests/ingest/test_office_pdf_ingestion.py`
- Modify: `docseg/ingest/pdf.py`

- [x] **Step 1: Write the failing PDF font-size heading test**

Append this test after `test_pdf_ingest_preserves_page_refs_and_bbox_metadata` in `tests/ingest/test_office_pdf_ingestion.py`:

```python
def test_pdf_ingest_detects_font_size_headings_and_heading_paths(
    monkeypatch,
) -> None:
    class FakeChar:
        def __init__(self, text: str, size: float) -> None:
            self._text = text
            self.size = size

        def get_text(self) -> str:
            return self._text

    class FakeLine:
        def __init__(
            self,
            text: str,
            size: float,
            bbox: tuple[float, float, float, float],
        ) -> None:
            self._text = text
            self.bbox = bbox
            self._chars = [FakeChar(char, size) for char in text]

        def __iter__(self):
            return iter(self._chars)

        def get_text(self) -> str:
            return self._text

    class FakeTextContainer:
        def __init__(self, lines: list[FakeLine]) -> None:
            self._lines = lines
            self.bbox = (0, 0, 100, 100)

        def __iter__(self):
            return iter(self._lines)

        def get_text(self) -> str:
            return "\n".join(line.get_text() for line in self._lines)

    fake_high_level = types.ModuleType("pdfminer.high_level")
    fake_layout = types.ModuleType("pdfminer.layout")
    fake_layout.LTTextContainer = FakeTextContainer
    fake_layout.LTChar = FakeChar

    def fake_extract_pages(_path: str):
        yield [
            FakeTextContainer(
                [
                    FakeLine("Introduction", 20.0, (1, 90, 99, 100)),
                    FakeLine("Body text continues.", 10.0, (1, 70, 99, 80)),
                    FakeLine("Methods", 18.0, (1, 50, 99, 60)),
                    FakeLine("Method body.", 10.0, (1, 30, 99, 40)),
                ]
            )
        ]

    fake_high_level.extract_pages = fake_extract_pages
    monkeypatch.setitem(sys.modules, "pdfminer", types.ModuleType("pdfminer"))
    monkeypatch.setitem(sys.modules, "pdfminer.high_level", fake_high_level)
    monkeypatch.setitem(sys.modules, "pdfminer.layout", fake_layout)

    document = pdf.ingest("sample.pdf")

    assert [block.text for block in document.blocks] == [
        "Introduction",
        "Body text continues.",
        "Methods",
        "Method body.",
    ]
    assert [block.kind for block in document.blocks] == [
        "heading",
        "paragraph",
        "heading",
        "paragraph",
    ]
    assert [block.heading_path for block in document.blocks] == [
        ["Introduction"],
        ["Introduction"],
        ["Methods"],
        ["Methods"],
    ]
    assert document.blocks[0].refs == {"page": 1}
    assert document.blocks[0].structural["bbox"] == (1.0, 90.0, 99.0, 100.0)
    assert document.blocks[0].structural["font_size"] == 20.0
    assert document.blocks[0].structural["heading_threshold"] > 10.0
```

- [x] **Step 2: Run the PDF font-size test to verify it fails**

Run:

```powershell
python -m pytest tests/ingest/test_office_pdf_ingestion.py::test_pdf_ingest_detects_font_size_headings_and_heading_paths -v
```

Expected: FAIL because current PDF ingestion emits one paragraph block per text container and ignores character font sizes.

- [x] **Step 3: Replace PDF ingestion with line-aware extraction**

Replace the full contents of `docseg/ingest/pdf.py` with:

```python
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
    return bbox  # type: ignore[return-value]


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
    from pdfminer.layout import LTChar, LTTextContainer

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
                        "refs": {"page": page_number},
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
                "kind": "heading" if is_heading else record.get("kind", "paragraph"),
                "refs": dict(record.get("refs", {})),
                "heading_path": list(heading_path),
                "structural": structural,
            }
        )

    return raw_pdf_blocks_to_document(str(source), raw_blocks)
```

- [x] **Step 4: Run PDF ingestion tests**

Run:

```powershell
python -m pytest tests/ingest/test_office_pdf_ingestion.py::test_pdf_ingest_preserves_page_refs_and_bbox_metadata tests/ingest/test_office_pdf_ingestion.py::test_pdf_ingest_detects_font_size_headings_and_heading_paths -v
```

Expected: PASS for the original bbox fallback test and the new font-size heading test.

- [x] **Step 5: Commit PDF ingestion**

Run:

```powershell
git add docseg/ingest/pdf.py tests/ingest/test_office_pdf_ingestion.py
git commit -m "Add PDF font heading hints"
```

Expected: commit succeeds with PDF ingestion and PDF test changes.

---

### Task 3: PPTX Placeholder Title Fallback

**Files:**
- Modify: `tests/ingest/test_office_pdf_ingestion.py`
- Modify: `docseg/ingest/pptx.py`

- [x] **Step 1: Update the existing PPTX title metadata expectation**

In `tests/ingest/test_office_pdf_ingestion.py`, change the final structural assertion in `test_pptx_ingest_uses_title_shape_and_inherits_heading_path` to:

```python
    assert [block.structural for block in document.blocks] == [
        {"shape_index": 1, "is_slide_title": True},
        {"shape_index": 0, "is_slide_title": False},
        {"shape_index": 2, "is_slide_title": False},
    ]
```

- [x] **Step 2: Write the failing PPTX placeholder-title test**

Append this test immediately after `test_pptx_ingest_uses_title_shape_and_inherits_heading_path` in `tests/ingest/test_office_pdf_ingestion.py`:

```python
def test_pptx_ingest_falls_back_to_title_placeholder(monkeypatch) -> None:
    class FakePlaceholderFormat:
        def __init__(self, idx: int) -> None:
            self.idx = idx

    class FakeShape:
        def __init__(
            self,
            text: str,
            *,
            has_text_frame: bool = True,
            placeholder_idx: int | None = None,
        ) -> None:
            self.text = text
            self.has_text_frame = has_text_frame
            self.is_placeholder = placeholder_idx is not None
            self._placeholder_idx = placeholder_idx

        @property
        def placeholder_format(self) -> FakePlaceholderFormat:
            if self._placeholder_idx is None:
                raise ValueError("shape is not a placeholder")
            return FakePlaceholderFormat(self._placeholder_idx)

    class FakeShapes:
        def __init__(self, shapes: list[FakeShape]) -> None:
            self._shapes = shapes
            self.title = None

        def __iter__(self):
            return iter(self._shapes)

    class FakeSlide:
        def __init__(self, shapes: FakeShapes) -> None:
            self.shapes = shapes

    class FakePresentation:
        def __init__(self) -> None:
            self.slides = [
                FakeSlide(
                    FakeShapes(
                        [
                            FakeShape("Body first"),
                            FakeShape("Fallback title", placeholder_idx=0),
                            FakeShape("Subtitle placeholder", placeholder_idx=1),
                            FakeShape("Body second"),
                        ]
                    )
                )
            ]

    fake_pptx = types.ModuleType("pptx")
    fake_pptx.Presentation = lambda _path: FakePresentation()
    monkeypatch.setitem(sys.modules, "pptx", fake_pptx)

    document = pptx.ingest("slides.pptx")

    assert [block.text for block in document.blocks] == [
        "Fallback title",
        "Body first",
        "Subtitle placeholder",
        "Body second",
    ]
    assert [block.kind for block in document.blocks] == [
        "heading",
        "paragraph",
        "paragraph",
        "paragraph",
    ]
    assert all(block.heading_path == ["Fallback title"] for block in document.blocks)
    assert [block.structural for block in document.blocks] == [
        {"shape_index": 1, "is_slide_title": True},
        {"shape_index": 0, "is_slide_title": False},
        {"shape_index": 2, "is_slide_title": False},
        {"shape_index": 3, "is_slide_title": False},
    ]
```

- [x] **Step 3: Run PPTX tests to verify they fail**

Run:

```powershell
python -m pytest tests/ingest/test_office_pdf_ingestion.py::test_pptx_ingest_uses_title_shape_and_inherits_heading_path tests/ingest/test_office_pdf_ingestion.py::test_pptx_ingest_falls_back_to_title_placeholder -v
```

Expected: FAIL because current PPTX ingestion does not populate `is_slide_title` and does not inspect placeholder metadata when `slide.shapes.title` is `None`.

- [x] **Step 4: Replace PPTX ingestion with title-placeholder helpers**

Replace the full contents of `docseg/ingest/pptx.py` with:

```python
from __future__ import annotations

from pathlib import Path
from typing import Any

from docseg.ingest.common import build_document_from_blocks, normalize_text
from docseg.schema import Document


def raw_slide_blocks_to_document(
    path: str, raw_blocks: list[dict[str, object]]
) -> Document:
    return build_document_from_blocks(path, "pptx", raw_blocks)


def _shape_text(shape: object) -> str:
    if not getattr(shape, "has_text_frame", False):
        return ""
    return normalize_text(str(getattr(shape, "text", "")))


def _is_title_placeholder(shape: object) -> bool:
    if not getattr(shape, "is_placeholder", False):
        return False
    try:
        placeholder = getattr(shape, "placeholder_format")
    except (AttributeError, ValueError):
        return False
    return getattr(placeholder, "idx", None) == 0


def _find_title_shape(slide: object) -> object | None:
    shapes = getattr(slide, "shapes")
    title_shape = getattr(shapes, "title", None)
    if title_shape is not None and _shape_text(title_shape):
        return title_shape
    for shape in shapes:
        if _is_title_placeholder(shape) and _shape_text(shape):
            return shape
    return None


def ingest(path: str | Path) -> Document:
    from pptx import Presentation

    source = Path(path)
    presentation = Presentation(str(source))
    raw_blocks: list[dict[str, Any]] = []

    for slide_index, slide in enumerate(presentation.slides, start=1):
        title_shape = _find_title_shape(slide)
        title_text = _shape_text(title_shape) if title_shape is not None else ""

        if title_shape is not None and title_text:
            for shape_index, shape in enumerate(slide.shapes):
                if shape is not title_shape:
                    continue
                raw_blocks.append(
                    {
                        "text": title_text,
                        "kind": "heading",
                        "refs": {"slide": slide_index},
                        "heading_path": [title_text],
                        "structural": {
                            "shape_index": shape_index,
                            "is_slide_title": True,
                        },
                    }
                )
                break

        for shape_index, shape in enumerate(slide.shapes):
            if shape is title_shape and title_text:
                continue

            text = _shape_text(shape)
            if not text:
                continue

            raw_blocks.append(
                {
                    "text": text,
                    "kind": "paragraph",
                    "refs": {"slide": slide_index},
                    "heading_path": [title_text] if title_text else [],
                    "structural": {
                        "shape_index": shape_index,
                        "is_slide_title": False,
                    },
                }
            )

    return raw_slide_blocks_to_document(str(source), raw_blocks)
```

- [x] **Step 5: Run PPTX tests**

Run:

```powershell
python -m pytest tests/ingest/test_office_pdf_ingestion.py::test_pptx_ingest_uses_title_shape_and_inherits_heading_path tests/ingest/test_office_pdf_ingestion.py::test_pptx_ingest_falls_back_to_title_placeholder -v
```

Expected: PASS for both PPTX tests.

- [x] **Step 6: Commit PPTX ingestion**

Run:

```powershell
git add docseg/ingest/pptx.py tests/ingest/test_office_pdf_ingestion.py
git commit -m "Add PPTX placeholder title fallback"
```

Expected: commit succeeds with PPTX ingestion and PPTX test changes.

---

### Task 4: Full Regression Verification

**Files:**
- Verify: all repository tests

- [x] **Step 1: Run the ingestion test module**

Run:

```powershell
python -m pytest tests/ingest -v
```

Expected: PASS for all ingestion tests.

- [x] **Step 2: Run the full test suite**

Run:

```powershell
python -m pytest
```

Expected: PASS for the full suite.

- [x] **Step 3: Inspect git status**

Run:

```powershell
git status --short
```

Expected: only pre-existing unrelated files remain untracked or modified. In this workspace, `segment_pato.json` may still appear as an unrelated untracked file and must not be staged unless the user explicitly requests it.

---

## Self-Review Notes

- Spec coverage: TXT numbered headings, lists, code, line refs, and heading paths are covered by Task 1. PDF font-size heading detection and fallback behavior are covered by Task 2. PPTX title fallback and title/body structural flags are covered by Task 3. Regression testing is covered by Task 4.
- No new dependency is introduced; the PDF implementation uses `pdfminer.six` only.
- The public schema remains unchanged because all new data is stored in existing `Block.refs`, `Block.heading_path`, and `Block.structural` fields.
