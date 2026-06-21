# Document Segmentation Quality Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Python CLI package that segments long documents into retrieval-oriented, topically coherent chunks using hierarchical embedding-based segmentation with structural priors and diagnostics.

**Architecture:** The implementation starts from a docs-only repository and creates a focused `docseg` package. Ingestion produces a hierarchical `Document -> Block[] -> Sentence[]` model; segmentation uses sentence/block embeddings, candidate boundary scoring, coarse/fine boundary selection, deterministic repair, and JSON diagnostics.

**Tech Stack:** Python 3.11+, dataclasses, argparse, numpy, pytest, sentence-transformers, pdfminer.six, python-docx, python-pptx, beautifulsoup4, markdown-it-py, scikit-learn optional for labels.

---

## Scope Check

This plan covers one cohesive subsystem: the `docseg` CLI pipeline. It includes scaffolding, schema, ingestion, embeddings, segmentation, repair, labels, CLI, and evaluation because each part is required to produce working, testable segmentation output from documents. The plan intentionally avoids supervised training, LLM boundary decisions, web service deployment, OCR correction, and full table reconstruction.

The current checkout is not a Git repository. Each task includes commit steps for workers executing inside a Git-backed worktree. In this checkout, `git rev-parse --is-inside-work-tree` is expected to fail; workers should skip the commit command and report that commits were skipped because no Git repository exists.

## File Structure

- Create: `pyproject.toml` - package metadata, dependencies, pytest configuration, CLI entry point.
- Create: `docseg/__init__.py` - package version.
- Create: `docseg/schema.py` - core dataclasses and JSON serialization contracts.
- Create: `docseg/ingest/__init__.py` - format dispatch.
- Create: `docseg/ingest/common.py` - shared text normalization, token estimates, block construction, sentence splitting.
- Create: `docseg/ingest/txt.py` - TXT ingestion.
- Create: `docseg/ingest/markdown.py` - Markdown ingestion with heading paths.
- Create: `docseg/ingest/html.py` - HTML ingestion with DOM heading paths.
- Create: `docseg/ingest/pdf.py` - PDF ingestion with page refs and layout text containers.
- Create: `docseg/ingest/docx.py` - DOCX ingestion with heading and list metadata.
- Create: `docseg/ingest/pptx.py` - PPTX ingestion with slide refs.
- Create: `docseg/segment/__init__.py` - segmentation package exports.
- Create: `docseg/segment/config.py` - segmentation and scoring configuration.
- Create: `docseg/segment/embed.py` - embedder protocol, sentence-transformers adapter, deterministic fake embedder for tests.
- Create: `docseg/segment/features.py` - boundary candidate feature extraction and scoring.
- Create: `docseg/segment/hierarchy.py` - coarse/fine segmentation and local boundary selection.
- Create: `docseg/segment/repair.py` - deterministic merge/split repair.
- Create: `docseg/label/__init__.py` - label package exports.
- Create: `docseg/label/topics.py` - optional keyword labels and clustering adapter hook.
- Create: `docseg/pipeline.py` - orchestration from path to `SegmentationResult`.
- Create: `docseg/cli.py` - argparse CLI.
- Create: `docseg/eval/__init__.py` - evaluation package exports.
- Create: `docseg/eval/metrics.py` - Pk, WinDiff, boundary precision/recall.
- Create: `tests/fixtures/` - small text fixtures.
- Create: `tests/test_schema.py` - schema serialization tests.
- Create: `tests/ingest/test_common.py` - normalization and sentence splitting tests.
- Create: `tests/ingest/test_txt_markdown_html.py` - lightweight ingestion tests.
- Create: `tests/segment/test_embed.py` - fake embedder and pooling tests.
- Create: `tests/segment/test_features.py` - candidate scoring tests.
- Create: `tests/segment/test_hierarchy.py` - coarse/fine boundary selection tests.
- Create: `tests/segment/test_repair.py` - merge/split repair tests.
- Create: `tests/test_pipeline_cli.py` - end-to-end pipeline and CLI tests with fake embeddings.
- Create: `tests/label/test_topics.py` - label fallback tests.
- Create: `tests/eval/test_metrics.py` - segmentation metric tests.

## Task 1: Project Scaffold

**Files:**
- Create: `pyproject.toml`
- Create: `docseg/__init__.py`
- Create: `docseg/ingest/__init__.py`
- Create: `docseg/segment/__init__.py`
- Create: `docseg/label/__init__.py`
- Create: `docseg/eval/__init__.py`

- [x] **Step 1: Create package metadata**

Create `pyproject.toml` with:

```toml
[build-system]
requires = ["setuptools>=69", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "document-segmentation"
version = "0.1.0"
description = "Unsupervised hierarchical document segmentation CLI"
readme = "docs/2026-06-20-document-segmentation-design.md"
requires-python = ">=3.11"
dependencies = [
  "numpy>=1.26",
  "pdfminer.six>=20231228",
  "python-docx>=1.1",
  "python-pptx>=0.6.23",
  "beautifulsoup4>=4.12",
  "markdown-it-py>=3.0",
  "sentence-transformers>=3.0",
]

[project.optional-dependencies]
labels = ["scikit-learn>=1.4"]
dev = ["pytest>=8.0"]

[project.scripts]
docseg = "docseg.cli:main"

[tool.setuptools.packages.find]
include = ["docseg*"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["."]
```

- [x] **Step 2: Create package marker files**

Create `docseg/__init__.py` with:

```python
"""Document segmentation CLI package."""

__version__ = "0.1.0"
```

Create `docseg/ingest/__init__.py` with:

```python
"""Document ingestion adapters."""
```

Create `docseg/segment/__init__.py` with:

```python
"""Segmentation algorithms."""
```

Create `docseg/label/__init__.py` with:

```python
"""Optional topic labeling."""
```

Create `docseg/eval/__init__.py` with:

```python
"""Segmentation evaluation helpers."""
```

- [x] **Step 3: Run import smoke test**

Run:

```powershell
python -c "import docseg; print(docseg.__version__)"
```

Expected: command exits `0` and prints `0.1.0`.

- [x] **Step 4: Commit scaffold when Git is available**

Run:

```powershell
git rev-parse --is-inside-work-tree
```

Expected in this checkout: `fatal: not a git repository`. If the command prints `true`, run:

```powershell
git add pyproject.toml docseg
git commit -m "Add Python package scaffold"
```

## Task 2: Core Schema

**Files:**
- Create: `docseg/schema.py`
- Create: `tests/test_schema.py`

- [x] **Step 1: Write failing schema tests**

Create `tests/test_schema.py` with:

```python
from docseg.schema import (
    Block,
    BoundaryDebug,
    Document,
    Segment,
    SegmentationResult,
    Sentence,
)


def test_document_block_sentence_relationships() -> None:
    sentence = Sentence(id=0, text="Alpha topic.", block_id=0)
    block = Block(
        id=0,
        text="Alpha topic.",
        kind="paragraph",
        sentence_ids=[0],
        token_count=3,
        refs={"page": 1},
        heading_path=["Intro"],
    )
    document = Document(
        path="sample.txt",
        format="txt",
        blocks=[block],
        sentences=[sentence],
    )

    assert document.num_sentences == 1
    assert document.total_tokens == 3
    assert document.blocks[0].heading_path == ["Intro"]


def test_segmentation_result_serializes_debug_fields() -> None:
    segment = Segment(
        segment_id=0,
        parent_region_id=0,
        text="Alpha topic.",
        sentence_range=(0, 1),
        block_range=(0, 1),
        token_count=3,
        start_ref={"page": 1},
        end_ref={"page": 1},
        confidence=0.88,
        boundary_before=BoundaryDebug(
            confidence=0.73,
            reasons=["semantic_valley", "target_size"],
            score_components={"semantic_valley_depth": 0.7},
        ),
    )
    result = SegmentationResult(
        source="sample.txt",
        format="txt",
        num_sentences=1,
        config={"target_min_tokens": 600},
        warning=None,
        diagnostics={"num_segments": 1},
        segments=[segment],
    )

    payload = result.to_dict()

    assert payload["segments"][0]["block_range"] == [0, 1]
    assert payload["segments"][0]["boundary_before"]["reasons"] == [
        "semantic_valley",
        "target_size",
    ]
    assert payload["diagnostics"] == {"num_segments": 1}
```

- [x] **Step 2: Run tests to verify failure**

Run:

```powershell
python -m pytest tests/test_schema.py -v
```

Expected: FAIL with `ModuleNotFoundError` or missing dataclass names.

- [x] **Step 3: Implement schema dataclasses**

Create `docseg/schema.py` with:

```python
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class Sentence:
    id: int
    text: str
    block_id: int
    start_char: int | None = None
    end_char: int | None = None


@dataclass(slots=True)
class Block:
    id: int
    text: str
    kind: str
    sentence_ids: list[int]
    token_count: int
    refs: dict[str, Any] = field(default_factory=dict)
    heading_path: list[str] = field(default_factory=list)
    structural: dict[str, Any] = field(default_factory=dict)
    noise_flags: list[str] = field(default_factory=list)


@dataclass(slots=True)
class Document:
    path: str
    format: str
    blocks: list[Block]
    sentences: list[Sentence]
    metadata: dict[str, Any] = field(default_factory=dict)
    warning: str | None = None

    @property
    def num_sentences(self) -> int:
        return len(self.sentences)

    @property
    def total_tokens(self) -> int:
        return sum(block.token_count for block in self.blocks)


@dataclass(slots=True)
class BoundaryDebug:
    confidence: float
    reasons: list[str]
    score_components: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class Segment:
    segment_id: int
    parent_region_id: int
    text: str
    sentence_range: tuple[int, int]
    block_range: tuple[int, int]
    token_count: int
    start_ref: dict[str, Any]
    end_ref: dict[str, Any]
    confidence: float
    boundary_before: BoundaryDebug | None = None
    topic_id: int | None = None
    topic_label: str | None = None
    topic_keywords: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["sentence_range"] = list(self.sentence_range)
        payload["block_range"] = list(self.block_range)
        if self.boundary_before is not None:
            payload["boundary_before"] = self.boundary_before.to_dict()
        return payload


@dataclass(slots=True)
class SegmentationResult:
    source: str
    format: str
    num_sentences: int
    config: dict[str, Any]
    warning: str | None
    diagnostics: dict[str, Any]
    segments: list[Segment]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "format": self.format,
            "num_sentences": self.num_sentences,
            "config": self.config,
            "warning": self.warning,
            "diagnostics": self.diagnostics,
            "segments": [segment.to_dict() for segment in self.segments],
        }
```

- [x] **Step 4: Run schema tests**

Run:

```powershell
python -m pytest tests/test_schema.py -v
```

Expected: PASS.

- [x] **Step 5: Commit schema when Git is available**

Run:

```powershell
git rev-parse --is-inside-work-tree
```

Expected in this checkout: `fatal: not a git repository`. If the command prints `true`, run:

```powershell
git add docseg/schema.py tests/test_schema.py
git commit -m "Add document segmentation schema"
```

## Task 3: Shared Ingestion Helpers

**Files:**
- Create: `docseg/ingest/common.py`
- Create: `tests/ingest/test_common.py`

- [x] **Step 1: Write failing helper tests**

Create `tests/ingest/test_common.py` with:

```python
from docseg.ingest.common import (
    build_document_from_blocks,
    estimate_tokens,
    normalize_text,
    split_sentences,
)


def test_normalize_text_collapses_whitespace() -> None:
    assert normalize_text(" A\\n\\n  B\\t C ") == "A B C"


def test_split_sentences_keeps_sentence_order() -> None:
    assert split_sentences("One topic. Two topic? Three topic!") == [
        "One topic.",
        "Two topic?",
        "Three topic!",
    ]


def test_estimate_tokens_is_positive_for_nonempty_text() -> None:
    assert estimate_tokens("alpha beta gamma") >= 3


def test_build_document_from_blocks_assigns_sentence_ids() -> None:
    document = build_document_from_blocks(
        path="sample.txt",
        format_name="txt",
        raw_blocks=[
            {
                "text": "Heading",
                "kind": "heading",
                "refs": {"page": 1},
                "heading_path": ["Heading"],
            },
            {
                "text": "Alpha starts here. Alpha continues.",
                "kind": "paragraph",
                "refs": {"page": 1},
                "heading_path": ["Heading"],
            },
        ],
    )

    assert len(document.blocks) == 2
    assert len(document.sentences) == 3
    assert document.blocks[1].sentence_ids == [1, 2]
    assert document.sentences[2].block_id == 1
```

- [x] **Step 2: Run tests to verify failure**

Run:

```powershell
python -m pytest tests/ingest/test_common.py -v
```

Expected: FAIL because `docseg.ingest.common` does not exist.

- [x] **Step 3: Implement shared ingestion helpers**

Create `docseg/ingest/common.py` with:

```python
from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from docseg.schema import Block, Document, Sentence

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\\s+")
_WHITESPACE_RE = re.compile(r"\\s+")


def normalize_text(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def estimate_tokens(text: str) -> int:
    words = re.findall(r"\\w+|[^\\w\\s]", text, flags=re.UNICODE)
    if not words:
        return 0
    return max(1, int(round(len(words) * 1.15)))


def split_sentences(text: str) -> list[str]:
    clean = normalize_text(text)
    if not clean:
        return []
    parts = _SENTENCE_SPLIT_RE.split(clean)
    return [part.strip() for part in parts if part.strip()]


def build_document_from_blocks(
    path: str,
    format_name: str,
    raw_blocks: Iterable[dict[str, Any]],
    metadata: dict[str, Any] | None = None,
) -> Document:
    blocks: list[Block] = []
    sentences: list[Sentence] = []

    for block_id, raw in enumerate(raw_blocks):
        text = normalize_text(str(raw.get("text", "")))
        sentence_texts = split_sentences(text) if text else []
        sentence_ids: list[int] = []
        for sentence_text in sentence_texts:
            sentence_id = len(sentences)
            sentence_ids.append(sentence_id)
            sentences.append(
                Sentence(id=sentence_id, text=sentence_text, block_id=block_id)
            )

        blocks.append(
            Block(
                id=block_id,
                text=text,
                kind=str(raw.get("kind", "paragraph")),
                sentence_ids=sentence_ids,
                token_count=estimate_tokens(text),
                refs=dict(raw.get("refs", {})),
                heading_path=list(raw.get("heading_path", [])),
                structural=dict(raw.get("structural", {})),
                noise_flags=list(raw.get("noise_flags", [])),
            )
        )

    warning = None if blocks else "No extractable text blocks found."
    return Document(
        path=path,
        format=format_name,
        blocks=blocks,
        sentences=sentences,
        metadata=metadata or {},
        warning=warning,
    )
```

- [x] **Step 4: Run helper tests**

Run:

```powershell
python -m pytest tests/ingest/test_common.py -v
```

Expected: PASS.

- [x] **Step 5: Commit ingestion helpers when Git is available**

Run:

```powershell
git rev-parse --is-inside-work-tree
```

Expected in this checkout: `fatal: not a git repository`. If the command prints `true`, run:

```powershell
git add docseg/ingest/common.py tests/ingest/test_common.py
git commit -m "Add shared ingestion helpers"
```

## Task 4: TXT, Markdown, And HTML Ingestion

**Files:**
- Modify: `docseg/ingest/__init__.py`
- Create: `docseg/ingest/txt.py`
- Create: `docseg/ingest/markdown.py`
- Create: `docseg/ingest/html.py`
- Create: `tests/ingest/test_txt_markdown_html.py`

- [x] **Step 1: Write failing lightweight ingestion tests**

Create `tests/ingest/test_txt_markdown_html.py` with:

```python
from pathlib import Path

from docseg.ingest import dispatch


def test_txt_ingestion_groups_blank_line_paragraphs(tmp_path: Path) -> None:
    path = tmp_path / "sample.txt"
    path.write_text("Alpha one.\\n\\nBeta two.", encoding="utf-8")

    document = dispatch(path)

    assert document.format == "txt"
    assert [block.text for block in document.blocks] == ["Alpha one.", "Beta two."]


def test_markdown_ingestion_preserves_heading_path(tmp_path: Path) -> None:
    path = tmp_path / "sample.md"
    path.write_text("# Chapter\\n\\nAlpha one.\\n\\n## Detail\\n\\nBeta two.", encoding="utf-8")

    document = dispatch(path)

    assert document.blocks[0].kind == "heading"
    assert document.blocks[1].heading_path == ["Chapter"]
    assert document.blocks[3].heading_path == ["Chapter", "Detail"]


def test_html_ingestion_preserves_heading_path(tmp_path: Path) -> None:
    path = tmp_path / "sample.html"
    path.write_text("<h1>Chapter</h1><p>Alpha one.</p><h2>Detail</h2><p>Beta two.</p>", encoding="utf-8")

    document = dispatch(path)

    assert document.blocks[0].kind == "heading"
    assert document.blocks[1].heading_path == ["Chapter"]
    assert document.blocks[3].heading_path == ["Chapter", "Detail"]
```

- [x] **Step 2: Run tests to verify failure**

Run:

```powershell
python -m pytest tests/ingest/test_txt_markdown_html.py -v
```

Expected: FAIL because `dispatch` and ingestion modules are not implemented.

- [x] **Step 3: Implement TXT ingestion**

Create `docseg/ingest/txt.py` with:

```python
from __future__ import annotations

import re
from pathlib import Path

from docseg.ingest.common import build_document_from_blocks
from docseg.schema import Document


def ingest(path: str | Path) -> Document:
    source = Path(path)
    text = source.read_text(encoding="utf-8")
    paragraphs = [part.strip() for part in re.split(r"\\n\\s*\\n+", text) if part.strip()]
    raw_blocks = [
        {"text": paragraph, "kind": "paragraph", "refs": {}, "heading_path": []}
        for paragraph in paragraphs
    ]
    return build_document_from_blocks(str(source), "txt", raw_blocks)
```

- [x] **Step 4: Implement Markdown ingestion**

Create `docseg/ingest/markdown.py` with:

```python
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
```

- [x] **Step 5: Implement HTML ingestion**

Create `docseg/ingest/html.py` with:

```python
from __future__ import annotations

from pathlib import Path

from bs4 import BeautifulSoup

from docseg.ingest.common import build_document_from_blocks, normalize_text
from docseg.schema import Document

_BLOCK_TAGS = {"p", "li", "td", "th", "caption"}
_HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}


def ingest(path: str | Path) -> Document:
    source = Path(path)
    soup = BeautifulSoup(source.read_text(encoding="utf-8"), "html.parser")
    heading_stack: list[str] = []
    raw_blocks: list[dict[str, object]] = []

    for element in soup.find_all([*_HEADING_TAGS, *_BLOCK_TAGS]):
        text = normalize_text(element.get_text(" "))
        if not text:
            continue
        name = element.name.lower()
        if name in _HEADING_TAGS:
            level = int(name[1])
            heading_stack = heading_stack[: level - 1]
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
        else:
            raw_blocks.append(
                {
                    "text": text,
                    "kind": "paragraph",
                    "refs": {},
                    "heading_path": list(heading_stack),
                }
            )

    return build_document_from_blocks(str(source), "html", raw_blocks)
```

- [x] **Step 6: Implement format dispatch**

Replace `docseg/ingest/__init__.py` with:

```python
from __future__ import annotations

from pathlib import Path

from docseg.schema import Document


class IngestionError(RuntimeError):
    def __init__(self, path: str | Path, cause: Exception) -> None:
        super().__init__(f"Failed to ingest {path}: {cause}")
        self.path = str(path)
        self.cause = cause


def dispatch(path: str | Path, format_override: str | None = None) -> Document:
    source = Path(path)
    format_name = (format_override or source.suffix.lstrip(".")).lower()
    if format_name == "markdown":
        format_name = "md"

    try:
        if format_name == "txt":
            from docseg.ingest import txt

            return txt.ingest(source)
        if format_name == "md":
            from docseg.ingest import markdown

            return markdown.ingest(source)
        if format_name == "html":
            from docseg.ingest import html

            return html.ingest(source)
        if format_name == "pdf":
            from docseg.ingest import pdf

            return pdf.ingest(source)
        if format_name == "docx":
            from docseg.ingest import docx

            return docx.ingest(source)
        if format_name == "pptx":
            from docseg.ingest import pptx

            return pptx.ingest(source)
    except Exception as exc:
        raise IngestionError(source, exc) from exc

    raise ValueError(f"Unsupported format: {format_name}")
```

- [x] **Step 7: Run lightweight ingestion tests**

Run:

```powershell
python -m pytest tests/ingest/test_txt_markdown_html.py -v
```

Expected: PASS.

- [x] **Step 8: Commit lightweight ingestion when Git is available**

Run:

```powershell
git rev-parse --is-inside-work-tree
```

Expected in this checkout: `fatal: not a git repository`. If the command prints `true`, run:

```powershell
git add docseg/ingest tests/ingest/test_txt_markdown_html.py
git commit -m "Add text markdown and html ingestion"
```

## Task 5: PDF, DOCX, And PPTX Ingestion

**Files:**
- Create: `docseg/ingest/pdf.py`
- Create: `docseg/ingest/docx.py`
- Create: `docseg/ingest/pptx.py`
- Create: `tests/ingest/test_office_pdf_ingestion.py`

- [x] **Step 1: Write tests for dependency-free helper behavior**

Create `tests/ingest/test_office_pdf_ingestion.py` with:

```python
from docseg.ingest.docx import style_to_heading_level
from docseg.ingest.pdf import raw_pdf_blocks_to_document
from docseg.ingest.pptx import raw_slide_blocks_to_document


def test_pdf_raw_blocks_preserve_page_refs() -> None:
    document = raw_pdf_blocks_to_document(
        "sample.pdf",
        [
            {"text": "Alpha page.", "kind": "paragraph", "refs": {"page": 1}},
            {"text": "Beta page.", "kind": "paragraph", "refs": {"page": 2}},
        ],
    )

    assert document.blocks[0].refs == {"page": 1}
    assert document.blocks[1].refs == {"page": 2}


def test_docx_heading_level_detection() -> None:
    assert style_to_heading_level("Heading 1") == 1
    assert style_to_heading_level("heading 3") == 3
    assert style_to_heading_level("Normal") is None


def test_pptx_raw_blocks_preserve_slide_refs() -> None:
    document = raw_slide_blocks_to_document(
        "sample.pptx",
        [
            {"text": "Slide title", "kind": "heading", "refs": {"slide": 1}},
            {"text": "Slide body.", "kind": "paragraph", "refs": {"slide": 1}},
        ],
    )

    assert document.blocks[0].refs == {"slide": 1}
    assert document.blocks[1].kind == "paragraph"
```

- [x] **Step 2: Run tests to verify failure**

Run:

```powershell
python -m pytest tests/ingest/test_office_pdf_ingestion.py -v
```

Expected: FAIL because the ingestion modules do not exist.

- [x] **Step 3: Implement PDF ingestion**

Create `docseg/ingest/pdf.py` with:

```python
from __future__ import annotations

from pathlib import Path

from pdfminer.high_level import extract_pages
from pdfminer.layout import LTTextContainer

from docseg.ingest.common import build_document_from_blocks, normalize_text
from docseg.schema import Document


def raw_pdf_blocks_to_document(path: str, raw_blocks: list[dict[str, object]]) -> Document:
    return build_document_from_blocks(path, "pdf", raw_blocks)


def ingest(path: str | Path) -> Document:
    source = Path(path)
    raw_blocks: list[dict[str, object]] = []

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
                        "bbox": tuple(float(value) for value in element.bbox),
                    },
                }
            )

    return raw_pdf_blocks_to_document(str(source), raw_blocks)
```

- [x] **Step 4: Implement DOCX ingestion**

Create `docseg/ingest/docx.py` with:

```python
from __future__ import annotations

import re
from pathlib import Path

from docx import Document as DocxDocument

from docseg.ingest.common import build_document_from_blocks, normalize_text
from docseg.schema import Document

_HEADING_RE = re.compile(r"^heading\\s+(\\d+)$", re.IGNORECASE)


def style_to_heading_level(style_name: str) -> int | None:
    match = _HEADING_RE.match(style_name.strip())
    if not match:
        return None
    return int(match.group(1))


def ingest(path: str | Path) -> Document:
    source = Path(path)
    doc = DocxDocument(str(source))
    heading_stack: list[str] = []
    raw_blocks: list[dict[str, object]] = []

    for paragraph in doc.paragraphs:
        text = normalize_text(paragraph.text)
        if not text:
            continue
        style_name = paragraph.style.name if paragraph.style is not None else ""
        heading_level = style_to_heading_level(style_name)
        if heading_level is not None:
            heading_stack = heading_stack[: heading_level - 1]
            heading_stack.append(text)
            raw_blocks.append(
                {
                    "text": text,
                    "kind": "heading",
                    "refs": {},
                    "heading_path": list(heading_stack),
                    "structural": {"heading_level": heading_level, "style": style_name},
                }
            )
        else:
            raw_blocks.append(
                {
                    "text": text,
                    "kind": "paragraph",
                    "refs": {},
                    "heading_path": list(heading_stack),
                    "structural": {"style": style_name},
                }
            )

    return build_document_from_blocks(str(source), "docx", raw_blocks)
```

- [x] **Step 5: Implement PPTX ingestion**

Create `docseg/ingest/pptx.py` with:

```python
from __future__ import annotations

from pathlib import Path

from pptx import Presentation

from docseg.ingest.common import build_document_from_blocks, normalize_text
from docseg.schema import Document


def raw_slide_blocks_to_document(path: str, raw_blocks: list[dict[str, object]]) -> Document:
    return build_document_from_blocks(path, "pptx", raw_blocks)


def ingest(path: str | Path) -> Document:
    source = Path(path)
    presentation = Presentation(str(source))
    raw_blocks: list[dict[str, object]] = []

    for slide_index, slide in enumerate(presentation.slides, start=1):
        for shape_index, shape in enumerate(slide.shapes):
            if not hasattr(shape, "text"):
                continue
            text = normalize_text(shape.text)
            if not text:
                continue
            kind = "heading" if shape_index == 0 else "paragraph"
            raw_blocks.append(
                {
                    "text": text,
                    "kind": kind,
                    "refs": {"slide": slide_index},
                    "heading_path": [text] if kind == "heading" else [],
                    "structural": {"shape_index": shape_index},
                }
            )

    return raw_slide_blocks_to_document(str(source), raw_blocks)
```

- [x] **Step 6: Run office/PDF helper tests**

Run:

```powershell
python -m pytest tests/ingest/test_office_pdf_ingestion.py -v
```

Expected: PASS.

- [x] **Step 7: Commit rich ingestion when Git is available**

Run:

```powershell
git rev-parse --is-inside-work-tree
```

Expected in this checkout: `fatal: not a git repository`. If the command prints `true`, run:

```powershell
git add docseg/ingest/pdf.py docseg/ingest/docx.py docseg/ingest/pptx.py tests/ingest/test_office_pdf_ingestion.py
git commit -m "Add pdf docx and pptx ingestion"
```

## Task 6: Embedding Abstraction

**Files:**
- Create: `docseg/segment/config.py`
- Create: `docseg/segment/embed.py`
- Create: `tests/segment/test_embed.py`

- [x] **Step 1: Write failing embedding tests**

Create `tests/segment/test_embed.py` with:

```python
import numpy as np

from docseg.ingest.common import build_document_from_blocks
from docseg.segment.config import SegmentationConfig
from docseg.segment.embed import FakeHashEmbedder, embed_document_blocks


def test_fake_hash_embedder_is_deterministic_and_normalized() -> None:
    embedder = FakeHashEmbedder(dim=8)

    first = embedder.encode(["alpha", "beta"])
    second = embedder.encode(["alpha", "beta"])

    assert first.shape == (2, 8)
    assert np.allclose(first, second)
    assert np.allclose(np.linalg.norm(first, axis=1), [1.0, 1.0])


def test_embed_document_blocks_pools_sentence_vectors() -> None:
    document = build_document_from_blocks(
        "sample.txt",
        "txt",
        [
            {"text": "Alpha one. Alpha two.", "kind": "paragraph"},
            {"text": "Beta one.", "kind": "paragraph"},
        ],
    )
    sentence_embeddings, block_embeddings = embed_document_blocks(
        document,
        FakeHashEmbedder(dim=8),
        SegmentationConfig(),
    )

    assert sentence_embeddings.shape == (3, 8)
    assert block_embeddings.shape == (2, 8)
```

- [x] **Step 2: Run tests to verify failure**

Run:

```powershell
python -m pytest tests/segment/test_embed.py -v
```

Expected: FAIL because config and embed modules do not exist.

- [x] **Step 3: Implement segmentation config**

Create `docseg/segment/config.py` with:

```python
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(slots=True)
class ScoreWeights:
    semantic: float = 1.0
    gain: float = 0.7
    structure: float = 0.8
    size: float = 0.6
    orphan: float = 1.0
    noise: float = 0.8


@dataclass(slots=True)
class SegmentationConfig:
    target_min_tokens: int = 600
    target_max_tokens: int = 1200
    min_segment_tokens: int = 120
    coarse_window_blocks: int | None = None
    fine_window_blocks: int | None = None
    coarse_min_score: float = 0.65
    fine_min_score: float = 0.45
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    device: str = "auto"
    batch_size: int = 32
    weights: ScoreWeights = field(default_factory=ScoreWeights)

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["weights"] = asdict(self.weights)
        return payload
```

- [x] **Step 4: Implement embedders**

Create `docseg/segment/embed.py` with:

```python
from __future__ import annotations

import hashlib
from typing import Protocol

import numpy as np

from docseg.schema import Document
from docseg.segment.config import SegmentationConfig


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray:
        ...


class FakeHashEmbedder:
    def __init__(self, dim: int = 32) -> None:
        self.dim = dim

    def encode(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            values = np.frombuffer(digest, dtype=np.uint8).astype(np.float32)
            values = np.resize(values, self.dim)
            values = values - values.mean()
            norm = np.linalg.norm(values)
            rows.append(values / norm if norm else values)
        return np.vstack(rows) if rows else np.zeros((0, self.dim), dtype=np.float32)


class SentenceTransformerEmbedder:
    def __init__(
        self,
        model_name: str,
        device: str = "auto",
        batch_size: int = 32,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        resolved_device = None if device == "auto" else device
        self.model = SentenceTransformer(model_name, device=resolved_device)
        self.batch_size = batch_size

    def encode(self, texts: list[str]) -> np.ndarray:
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(embeddings, dtype=np.float32)


def _normalized_mean(vectors: np.ndarray) -> np.ndarray:
    if len(vectors) == 0:
        return np.zeros((vectors.shape[1],), dtype=np.float32)
    pooled = vectors.mean(axis=0)
    norm = np.linalg.norm(pooled)
    return pooled / norm if norm else pooled


def embed_document_blocks(
    document: Document,
    embedder: Embedder,
    config: SegmentationConfig,
) -> tuple[np.ndarray, np.ndarray]:
    sentence_texts = [sentence.text for sentence in document.sentences]
    sentence_embeddings = embedder.encode(sentence_texts)
    if sentence_embeddings.size == 0:
        return sentence_embeddings, np.zeros((len(document.blocks), 0), dtype=np.float32)

    block_vectors = []
    for block in document.blocks:
        vectors = sentence_embeddings[block.sentence_ids]
        block_vectors.append(_normalized_mean(vectors))
    return sentence_embeddings, np.vstack(block_vectors).astype(np.float32)
```

- [x] **Step 5: Run embedding tests**

Run:

```powershell
python -m pytest tests/segment/test_embed.py -v
```

Expected: PASS.

- [x] **Step 6: Commit embedding abstraction when Git is available**

Run:

```powershell
git rev-parse --is-inside-work-tree
```

Expected in this checkout: `fatal: not a git repository`. If the command prints `true`, run:

```powershell
git add docseg/segment/config.py docseg/segment/embed.py tests/segment/test_embed.py
git commit -m "Add embedding abstraction"
```

## Task 7: Candidate Boundary Features

**Files:**
- Create: `docseg/segment/features.py`
- Create: `tests/segment/test_features.py`

- [x] **Step 1: Write failing feature tests**

Create `tests/segment/test_features.py` with:

```python
import numpy as np

from docseg.ingest.common import build_document_from_blocks
from docseg.segment.config import SegmentationConfig
from docseg.segment.features import build_candidates, cosine_similarity


def test_cosine_similarity_handles_zero_vectors() -> None:
    assert cosine_similarity(np.array([0.0, 0.0]), np.array([1.0, 0.0])) == 0.0


def test_build_candidates_boosts_heading_boundary() -> None:
    document = build_document_from_blocks(
        "sample.txt",
        "txt",
        [
            {"text": "Alpha.", "kind": "paragraph"},
            {"text": "New Section", "kind": "heading", "structural": {"heading_level": 1}},
            {"text": "Beta.", "kind": "paragraph"},
        ],
    )
    embeddings = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )

    candidates = build_candidates(document, embeddings, 0, 3, window_blocks=1, config=SegmentationConfig())

    heading_candidate = next(candidate for candidate in candidates if candidate.gap_index == 1)
    assert heading_candidate.structural_prior > 0.0
    assert heading_candidate.score > 0.0
```

- [x] **Step 2: Run tests to verify failure**

Run:

```powershell
python -m pytest tests/segment/test_features.py -v
```

Expected: FAIL because `features.py` does not exist.

- [x] **Step 3: Implement candidate feature extraction**

Create `docseg/segment/features.py` with:

```python
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from docseg.schema import Document
from docseg.segment.config import SegmentationConfig

_SECTION_NUMBER_RE = re.compile(r"^\\s*(\\d+\\.)+\\s+")


@dataclass(slots=True)
class BoundaryCandidate:
    gap_index: int
    semantic_valley_depth: float
    coherence_gain: float
    structural_prior: float
    size_prior: float
    orphan_penalty: float
    extraction_noise_penalty: float
    score: float
    reasons: list[str]


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return float(np.dot(left, right) / (left_norm * right_norm))


def _mean_vector(embeddings: np.ndarray) -> np.ndarray:
    if len(embeddings) == 0:
        return np.zeros((embeddings.shape[1],), dtype=np.float32)
    return embeddings.mean(axis=0)


def _window_similarity(
    embeddings: np.ndarray,
    gap_index: int,
    start: int,
    end: int,
    window_blocks: int,
) -> float:
    left_start = max(start, gap_index - window_blocks)
    right_end = min(end, gap_index + window_blocks)
    left = _mean_vector(embeddings[left_start:gap_index])
    right = _mean_vector(embeddings[gap_index:right_end])
    return cosine_similarity(left, right)


def _local_valley_depth(scores: list[float], position: int, radius: int = 2) -> float:
    valley = scores[position]
    left_peak = max(scores[max(0, position - radius) : position + 1])
    right_peak = max(scores[position : min(len(scores), position + radius + 1)])
    return max(0.0, (left_peak - valley) + (right_peak - valley))


def _coherence_gain(embeddings: np.ndarray, start: int, gap_index: int, end: int) -> float:
    whole = _mean_vector(embeddings[start:end])
    left = _mean_vector(embeddings[start:gap_index])
    right = _mean_vector(embeddings[gap_index:end])
    split_similarity = (cosine_similarity(left, left) + cosine_similarity(right, right)) / 2.0
    whole_similarity = cosine_similarity(whole, _mean_vector(embeddings[start:end]))
    return max(0.0, split_similarity - whole_similarity)


def _structural_prior(document: Document, gap_index: int) -> tuple[float, list[str]]:
    next_block = document.blocks[gap_index]
    prev_block = document.blocks[gap_index - 1]
    score = 0.0
    reasons: list[str] = []

    if next_block.kind == "heading":
        score += 0.7
        reasons.append("heading_prior")
    if next_block.structural.get("heading_level") == 1:
        score += 0.2
        reasons.append("top_heading")
    if _SECTION_NUMBER_RE.match(next_block.text):
        score += 0.3
        reasons.append("section_number")
    if prev_block.refs.get("page") != next_block.refs.get("page") and next_block.refs.get("page") is not None:
        score += 0.1
        reasons.append("page_transition")
    if prev_block.refs.get("slide") != next_block.refs.get("slide") and next_block.refs.get("slide") is not None:
        score += 0.2
        reasons.append("slide_transition")

    return min(score, 1.0), reasons


def _size_prior(document: Document, start: int, gap_index: int, config: SegmentationConfig) -> float:
    token_count = sum(block.token_count for block in document.blocks[start:gap_index])
    midpoint = (config.target_min_tokens + config.target_max_tokens) / 2.0
    if token_count <= 0:
        return 0.0
    if config.target_min_tokens <= token_count <= config.target_max_tokens:
        return 1.0
    distance = abs(token_count - midpoint) / midpoint
    return max(0.0, 1.0 - distance)


def _orphan_penalty(document: Document, start: int, gap_index: int, end: int, config: SegmentationConfig) -> float:
    left_tokens = sum(block.token_count for block in document.blocks[start:gap_index])
    right_tokens = sum(block.token_count for block in document.blocks[gap_index:end])
    penalty = 0.0
    if left_tokens < config.min_segment_tokens:
        penalty += 0.6
    if right_tokens < config.min_segment_tokens:
        penalty += 0.6
    if document.blocks[gap_index - 1].kind == "heading":
        penalty += 0.4
    return min(penalty, 1.0)


def _noise_penalty(document: Document, gap_index: int) -> float:
    flags = document.blocks[gap_index - 1].noise_flags + document.blocks[gap_index].noise_flags
    noisy = {"header", "footer", "page_number", "ocr_noise", "boilerplate"}
    return min(1.0, 0.25 * sum(1 for flag in flags if flag in noisy))


def build_candidates(
    document: Document,
    block_embeddings: np.ndarray,
    start: int,
    end: int,
    window_blocks: int,
    config: SegmentationConfig,
) -> list[BoundaryCandidate]:
    if end - start < 2:
        return []

    similarities = [
        _window_similarity(block_embeddings, gap, start, end, window_blocks)
        for gap in range(start + 1, end)
    ]
    candidates: list[BoundaryCandidate] = []

    for offset, gap_index in enumerate(range(start + 1, end)):
        semantic = _local_valley_depth(similarities, offset)
        gain = _coherence_gain(block_embeddings, start, gap_index, end)
        structural, structural_reasons = _structural_prior(document, gap_index)
        size = _size_prior(document, start, gap_index, config)
        orphan = _orphan_penalty(document, start, gap_index, end, config)
        noise = _noise_penalty(document, gap_index)
        weights = config.weights
        score = (
            weights.semantic * semantic
            + weights.gain * gain
            + weights.structure * structural
            + weights.size * size
            - weights.orphan * orphan
            - weights.noise * noise
        )
        reasons = list(structural_reasons)
        if semantic > 0.05:
            reasons.append("semantic_valley")
        if size > 0.7:
            reasons.append("target_size")
        candidates.append(
            BoundaryCandidate(
                gap_index=gap_index,
                semantic_valley_depth=semantic,
                coherence_gain=gain,
                structural_prior=structural,
                size_prior=size,
                orphan_penalty=orphan,
                extraction_noise_penalty=noise,
                score=score,
                reasons=reasons,
            )
        )
    return candidates
```

- [x] **Step 4: Run feature tests**

Run:

```powershell
python -m pytest tests/segment/test_features.py -v
```

Expected: PASS.

- [x] **Step 5: Commit feature extraction when Git is available**

Run:

```powershell
git rev-parse --is-inside-work-tree
```

Expected in this checkout: `fatal: not a git repository`. If the command prints `true`, run:

```powershell
git add docseg/segment/features.py tests/segment/test_features.py
git commit -m "Add boundary candidate scoring"
```

## Task 8: Hierarchical Segmentation

**Files:**
- Create: `docseg/segment/hierarchy.py`
- Create: `tests/segment/test_hierarchy.py`

- [ ] **Step 1: Write failing hierarchy tests**

Create `tests/segment/test_hierarchy.py` with:

```python
import numpy as np

from docseg.ingest.common import build_document_from_blocks
from docseg.segment.config import SegmentationConfig
from docseg.segment.hierarchy import segment_blocks


def test_short_document_returns_single_region() -> None:
    document = build_document_from_blocks(
        "sample.txt",
        "txt",
        [{"text": "Alpha.", "kind": "paragraph"}],
    )
    spans, diagnostics = segment_blocks(document, np.array([[1.0, 0.0]], dtype=np.float32), SegmentationConfig())

    assert spans == [(0, 1)]
    assert diagnostics["num_final_segments"] == 1


def test_heading_boundary_splits_oversized_region() -> None:
    document = build_document_from_blocks(
        "sample.txt",
        "txt",
        [
            {"text": "Alpha text " * 80, "kind": "paragraph"},
            {"text": "New Section", "kind": "heading", "structural": {"heading_level": 1}},
            {"text": "Beta text " * 80, "kind": "paragraph"},
        ],
    )
    embeddings = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    config = SegmentationConfig(target_min_tokens=40, target_max_tokens=120, min_segment_tokens=20)

    spans, diagnostics = segment_blocks(document, embeddings, config)

    assert spans == [(0, 1), (1, 3)]
    assert diagnostics["num_coarse_regions"] >= 1
```

- [ ] **Step 2: Run tests to verify failure**

Run:

```powershell
python -m pytest tests/segment/test_hierarchy.py -v
```

Expected: FAIL because `hierarchy.py` does not exist.

- [ ] **Step 3: Implement hierarchical boundary selection**

Create `docseg/segment/hierarchy.py` with:

```python
from __future__ import annotations

from dataclasses import asdict

import numpy as np

from docseg.schema import BoundaryDebug, Document
from docseg.segment.config import SegmentationConfig
from docseg.segment.features import BoundaryCandidate, build_candidates


def _region_tokens(document: Document, start: int, end: int) -> int:
    return sum(block.token_count for block in document.blocks[start:end])


def _auto_window(region_size: int, fine: bool) -> int:
    if fine:
        return max(1, min(5, region_size // 4 or 1))
    return max(2, min(12, region_size // 8 or 2))


def _select_best_candidate(
    candidates: list[BoundaryCandidate],
    min_score: float,
) -> BoundaryCandidate | None:
    eligible = [candidate for candidate in candidates if candidate.score >= min_score]
    if not eligible:
        return None
    return max(eligible, key=lambda candidate: candidate.score)


def _debug_from_candidate(candidate: BoundaryCandidate) -> BoundaryDebug:
    confidence = max(0.0, min(1.0, candidate.score))
    return BoundaryDebug(
        confidence=confidence,
        reasons=candidate.reasons,
        score_components={
            "semantic_valley_depth": candidate.semantic_valley_depth,
            "coherence_gain": candidate.coherence_gain,
            "structural_prior": candidate.structural_prior,
            "size_prior": candidate.size_prior,
            "orphan_penalty": candidate.orphan_penalty,
            "extraction_noise_penalty": candidate.extraction_noise_penalty,
        },
    )


def _split_region(
    document: Document,
    block_embeddings: np.ndarray,
    start: int,
    end: int,
    config: SegmentationConfig,
    fine: bool,
) -> tuple[list[tuple[int, int]], dict[int, BoundaryDebug]]:
    token_count = _region_tokens(document, start, end)
    if token_count <= config.target_max_tokens or end - start < 2:
        return [(start, end)], {}

    window = config.fine_window_blocks if fine else config.coarse_window_blocks
    window_blocks = window or _auto_window(end - start, fine=fine)
    min_score = config.fine_min_score if fine else config.coarse_min_score
    candidates = build_candidates(document, block_embeddings, start, end, window_blocks, config)
    best = _select_best_candidate(candidates, min_score)
    if best is None:
        forced = max(candidates, key=lambda candidate: candidate.size_prior, default=None)
        if forced is None:
            return [(start, end)], {}
        best = forced

    left_spans, left_debug = _split_region(document, block_embeddings, start, best.gap_index, config, fine=True)
    right_spans, right_debug = _split_region(document, block_embeddings, best.gap_index, end, config, fine=True)
    debug = {**left_debug, **right_debug, best.gap_index: _debug_from_candidate(best)}
    return [*left_spans, *right_spans], debug


def segment_blocks(
    document: Document,
    block_embeddings: np.ndarray,
    config: SegmentationConfig,
) -> tuple[list[tuple[int, int]], dict[str, object]]:
    if not document.blocks:
        return [], {"num_coarse_regions": 0, "num_final_segments": 0, "boundary_debug": {}}

    spans, boundary_debug = _split_region(
        document,
        block_embeddings,
        0,
        len(document.blocks),
        config,
        fine=False,
    )
    diagnostics = {
        "num_coarse_regions": max(1, len(spans)),
        "num_final_segments": len(spans),
        "boundary_debug": {
            str(gap): debug.to_dict() for gap, debug in sorted(boundary_debug.items())
        },
        "config": config.to_dict(),
    }
    return spans, diagnostics
```

- [ ] **Step 4: Run hierarchy tests**

Run:

```powershell
python -m pytest tests/segment/test_hierarchy.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit hierarchy implementation when Git is available**

Run:

```powershell
git rev-parse --is-inside-work-tree
```

Expected in this checkout: `fatal: not a git repository`. If the command prints `true`, run:

```powershell
git add docseg/segment/hierarchy.py tests/segment/test_hierarchy.py
git commit -m "Add hierarchical segmentation"
```

## Task 9: Repair Pass

**Files:**
- Create: `docseg/segment/repair.py`
- Create: `tests/segment/test_repair.py`

- [ ] **Step 1: Write failing repair tests**

Create `tests/segment/test_repair.py` with:

```python
from docseg.ingest.common import build_document_from_blocks
from docseg.segment.config import SegmentationConfig
from docseg.segment.repair import repair_spans


def test_repair_merges_tiny_heading_with_following_body() -> None:
    document = build_document_from_blocks(
        "sample.txt",
        "txt",
        [
            {"text": "Heading", "kind": "heading"},
            {"text": "Alpha body " * 100, "kind": "paragraph"},
        ],
    )
    spans = repair_spans(document, [(0, 1), (1, 2)], SegmentationConfig(min_segment_tokens=20))

    assert spans == [(0, 2)]


def test_repair_keeps_reasonable_spans() -> None:
    document = build_document_from_blocks(
        "sample.txt",
        "txt",
        [
            {"text": "Alpha body " * 100, "kind": "paragraph"},
            {"text": "Beta body " * 100, "kind": "paragraph"},
        ],
    )
    spans = repair_spans(document, [(0, 1), (1, 2)], SegmentationConfig(min_segment_tokens=20))

    assert spans == [(0, 1), (1, 2)]
```

- [ ] **Step 2: Run tests to verify failure**

Run:

```powershell
python -m pytest tests/segment/test_repair.py -v
```

Expected: FAIL because `repair.py` does not exist.

- [ ] **Step 3: Implement deterministic repair**

Create `docseg/segment/repair.py` with:

```python
from __future__ import annotations

from docseg.schema import Document
from docseg.segment.config import SegmentationConfig


def _span_tokens(document: Document, span: tuple[int, int]) -> int:
    start, end = span
    return sum(block.token_count for block in document.blocks[start:end])


def repair_spans(
    document: Document,
    spans: list[tuple[int, int]],
    config: SegmentationConfig,
) -> list[tuple[int, int]]:
    if not spans:
        return []

    repaired: list[tuple[int, int]] = []
    index = 0
    while index < len(spans):
        span = spans[index]
        tokens = _span_tokens(document, span)
        single_heading = (
            span[1] - span[0] == 1
            and document.blocks[span[0]].kind == "heading"
        )
        if (tokens < config.min_segment_tokens or single_heading) and index + 1 < len(spans):
            next_span = spans[index + 1]
            repaired.append((span[0], next_span[1]))
            index += 2
            continue
        if tokens < config.min_segment_tokens and repaired:
            previous = repaired.pop()
            repaired.append((previous[0], span[1]))
            index += 1
            continue
        repaired.append(span)
        index += 1

    return repaired
```

- [ ] **Step 4: Run repair tests**

Run:

```powershell
python -m pytest tests/segment/test_repair.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit repair pass when Git is available**

Run:

```powershell
git rev-parse --is-inside-work-tree
```

Expected in this checkout: `fatal: not a git repository`. If the command prints `true`, run:

```powershell
git add docseg/segment/repair.py tests/segment/test_repair.py
git commit -m "Add segment repair pass"
```

## Task 10: Pipeline And Serialization

**Files:**
- Create: `docseg/pipeline.py`
- Create: `tests/test_pipeline_cli.py`

- [ ] **Step 1: Write failing pipeline test**

Create `tests/test_pipeline_cli.py` with:

```python
from pathlib import Path

from docseg.pipeline import run_pipeline
from docseg.segment.embed import FakeHashEmbedder


def test_pipeline_returns_segments_and_diagnostics(tmp_path: Path) -> None:
    path = tmp_path / "sample.txt"
    path.write_text("Alpha body " * 100 + "\\n\\n# Beta\\n\\n" + "Beta body " * 100, encoding="utf-8")

    result = run_pipeline(
        path,
        embedder=FakeHashEmbedder(dim=8),
        labels=False,
        target_min_tokens=40,
        target_max_tokens=120,
    )
    payload = result.to_dict()

    assert payload["source"].endswith("sample.txt")
    assert payload["segments"]
    assert "num_final_segments" in payload["diagnostics"]
    assert payload["segments"][0]["token_count"] > 0
```

- [ ] **Step 2: Run pipeline test to verify failure**

Run:

```powershell
python -m pytest tests/test_pipeline_cli.py::test_pipeline_returns_segments_and_diagnostics -v
```

Expected: FAIL because `pipeline.py` does not exist.

- [ ] **Step 3: Implement pipeline orchestration**

Create `docseg/pipeline.py` with:

```python
from __future__ import annotations

from pathlib import Path

from docseg.ingest import dispatch
from docseg.schema import BoundaryDebug, Segment, SegmentationResult
from docseg.segment.config import SegmentationConfig
from docseg.segment.embed import Embedder, SentenceTransformerEmbedder, embed_document_blocks
from docseg.segment.hierarchy import segment_blocks
from docseg.segment.repair import repair_spans


def _segment_text(document, start: int, end: int) -> str:
    return "\\n\\n".join(block.text for block in document.blocks[start:end] if block.text)


def _sentence_range(document, start: int, end: int) -> tuple[int, int]:
    sentence_ids = [
        sentence_id
        for block in document.blocks[start:end]
        for sentence_id in block.sentence_ids
    ]
    if not sentence_ids:
        return (0, 0)
    return (min(sentence_ids), max(sentence_ids) + 1)


def _boundary_debug(diagnostics: dict[str, object], start: int) -> BoundaryDebug | None:
    raw = diagnostics.get("boundary_debug", {})
    if not isinstance(raw, dict):
        return None
    entry = raw.get(str(start))
    if not isinstance(entry, dict):
        return None
    return BoundaryDebug(
        confidence=float(entry.get("confidence", 0.0)),
        reasons=list(entry.get("reasons", [])),
        score_components=dict(entry.get("score_components", {})),
    )


def run_pipeline(
    input_file: str | Path,
    *,
    format_override: str | None = None,
    embedder: Embedder | None = None,
    labels: bool = True,
    target_min_tokens: int = 600,
    target_max_tokens: int = 1200,
) -> SegmentationResult:
    document = dispatch(input_file, format_override)
    config = SegmentationConfig(
        target_min_tokens=target_min_tokens,
        target_max_tokens=target_max_tokens,
    )
    active_embedder = embedder or SentenceTransformerEmbedder(
        config.embedding_model,
        device=config.device,
        batch_size=config.batch_size,
    )
    _, block_embeddings = embed_document_blocks(document, active_embedder, config)
    spans, diagnostics = segment_blocks(document, block_embeddings, config)
    spans = repair_spans(document, spans, config)
    diagnostics["num_final_segments"] = len(spans)

    segments: list[Segment] = []
    for segment_id, (start, end) in enumerate(spans):
        start_block = document.blocks[start]
        end_block = document.blocks[end - 1]
        segments.append(
            Segment(
                segment_id=segment_id,
                parent_region_id=0,
                text=_segment_text(document, start, end),
                sentence_range=_sentence_range(document, start, end),
                block_range=(start, end),
                token_count=sum(block.token_count for block in document.blocks[start:end]),
                start_ref={**start_block.refs, "heading_path": start_block.heading_path},
                end_ref=end_block.refs,
                confidence=1.0,
                boundary_before=_boundary_debug(diagnostics, start) if start > 0 else None,
            )
        )

    if labels:
        from docseg.label.topics import assign_labels

        assign_labels(segments)

    return SegmentationResult(
        source=str(input_file),
        format=document.format,
        num_sentences=document.num_sentences,
        config=config.to_dict(),
        warning=document.warning,
        diagnostics=diagnostics,
        segments=segments,
    )
```

- [ ] **Step 4: Run pipeline test**

Run:

```powershell
python -m pytest tests/test_pipeline_cli.py::test_pipeline_returns_segments_and_diagnostics -v
```

Expected: PASS once Task 11 label module exists or this test passes with `labels=False`.

- [ ] **Step 5: Commit pipeline when Git is available**

Run:

```powershell
git rev-parse --is-inside-work-tree
```

Expected in this checkout: `fatal: not a git repository`. If the command prints `true`, run:

```powershell
git add docseg/pipeline.py tests/test_pipeline_cli.py
git commit -m "Add segmentation pipeline"
```

## Task 11: Optional Topic Labels

**Files:**
- Create: `docseg/label/topics.py`
- Create: `tests/label/test_topics.py`

- [ ] **Step 1: Write failing label tests**

Create `tests/label/test_topics.py` with:

```python
from docseg.schema import Segment
from docseg.label.topics import assign_labels, keywords_for_text


def test_keywords_for_text_ignores_short_stop_words() -> None:
    assert keywords_for_text("the alpha alpha beta of")[:2] == ["alpha", "beta"]


def test_assign_labels_mutates_segments_with_keyword_label() -> None:
    segment = Segment(
        segment_id=0,
        parent_region_id=0,
        text="alpha alpha beta",
        sentence_range=(0, 1),
        block_range=(0, 1),
        token_count=3,
        start_ref={},
        end_ref={},
        confidence=1.0,
    )

    assign_labels([segment])

    assert segment.topic_id is None
    assert segment.topic_label == "alpha beta"
    assert segment.topic_keywords == ["alpha", "beta"]
```

- [ ] **Step 2: Run tests to verify failure**

Run:

```powershell
python -m pytest tests/label/test_topics.py -v
```

Expected: FAIL because `topics.py` does not exist.

- [ ] **Step 3: Implement keyword fallback labels**

Create `docseg/label/topics.py` with:

```python
from __future__ import annotations

import re
from collections import Counter

from docseg.schema import Segment

_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "of",
    "on",
    "or",
    "the",
    "to",
    "with",
}


def keywords_for_text(text: str, limit: int = 3) -> list[str]:
    tokens = [
        token.lower()
        for token in re.findall(r"\\b\\w{3,}\\b", text, flags=re.UNICODE)
        if token.lower() not in _STOPWORDS
    ]
    counts = Counter(tokens)
    return [word for word, _ in counts.most_common(limit)]


def assign_labels(segments: list[Segment]) -> None:
    for segment in segments:
        keywords = keywords_for_text(segment.text)
        segment.topic_id = None
        segment.topic_keywords = keywords
        segment.topic_label = " ".join(keywords[:2]) if keywords else None
```

- [ ] **Step 4: Run label tests**

Run:

```powershell
python -m pytest tests/label/test_topics.py -v
```

Expected: PASS.

- [ ] **Step 5: Run pipeline test with labels enabled**

Run:

```powershell
python -m pytest tests/test_pipeline_cli.py::test_pipeline_returns_segments_and_diagnostics -v
```

Expected: PASS.

- [ ] **Step 6: Commit labels when Git is available**

Run:

```powershell
git rev-parse --is-inside-work-tree
```

Expected in this checkout: `fatal: not a git repository`. If the command prints `true`, run:

```powershell
git add docseg/label/topics.py tests/label/test_topics.py
git commit -m "Add keyword topic labels"
```

## Task 12: CLI

**Files:**
- Create: `docseg/cli.py`
- Modify: `tests/test_pipeline_cli.py`

- [ ] **Step 1: Add failing CLI test**

Append this test to `tests/test_pipeline_cli.py`:

```python
import json
import subprocess
import sys


def test_cli_writes_json_with_fake_embedder(tmp_path: Path) -> None:
    path = tmp_path / "sample.txt"
    output = tmp_path / "segments.json"
    path.write_text("Alpha body " * 100, encoding="utf-8")

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "docseg.cli",
            str(path),
            "-o",
            str(output),
            "--test-fake-embedder",
            "--no-labels",
            "--target-min-tokens",
            "40",
            "--target-max-tokens",
            "120",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["segments"]
```

- [ ] **Step 2: Run CLI test to verify failure**

Run:

```powershell
python -m pytest tests/test_pipeline_cli.py::test_cli_writes_json_with_fake_embedder -v
```

Expected: FAIL because `docseg.cli` does not exist.

- [ ] **Step 3: Implement CLI**

Create `docseg/cli.py` with:

```python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from docseg.ingest import IngestionError
from docseg.pipeline import run_pipeline
from docseg.segment.embed import FakeHashEmbedder


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="docseg")
    parser.add_argument("input_file")
    parser.add_argument("-o", "--output")
    parser.add_argument("--format", choices=["pdf", "docx", "pptx", "html", "md", "txt"])
    parser.add_argument("--target-min-tokens", type=int, default=600)
    parser.add_argument("--target-max-tokens", type=int, default=1200)
    parser.add_argument("--no-labels", action="store_true")
    parser.add_argument(
        "--test-fake-embedder",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    embedder = FakeHashEmbedder() if args.test_fake_embedder else None

    try:
        result = run_pipeline(
            args.input_file,
            format_override=args.format,
            embedder=embedder,
            labels=not args.no_labels,
            target_min_tokens=args.target_min_tokens,
            target_max_tokens=args.target_max_tokens,
        )
    except IngestionError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    payload = json.dumps(result.to_dict(), ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(payload + "\\n", encoding="utf-8")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run CLI test**

Run:

```powershell
python -m pytest tests/test_pipeline_cli.py::test_cli_writes_json_with_fake_embedder -v
```

Expected: PASS.

- [ ] **Step 5: Commit CLI when Git is available**

Run:

```powershell
git rev-parse --is-inside-work-tree
```

Expected in this checkout: `fatal: not a git repository`. If the command prints `true`, run:

```powershell
git add docseg/cli.py tests/test_pipeline_cli.py pyproject.toml
git commit -m "Add docseg CLI"
```

## Task 13: Evaluation Metrics

**Files:**
- Create: `docseg/eval/metrics.py`
- Create: `tests/eval/test_metrics.py`

- [ ] **Step 1: Write failing metric tests**

Create `tests/eval/test_metrics.py` with:

```python
from docseg.eval.metrics import boundary_precision_recall, pk, windiff


def test_boundary_precision_recall_with_tolerance() -> None:
    precision, recall = boundary_precision_recall([10, 20], [11, 30], tolerance=1)

    assert precision == 0.5
    assert recall == 0.5


def test_pk_and_windiff_are_zero_for_identical_boundaries() -> None:
    reference = [3, 6]
    predicted = [3, 6]

    assert pk(reference, predicted, n_units=9, window_size=3) == 0.0
    assert windiff(reference, predicted, n_units=9, window_size=3) == 0.0
```

- [ ] **Step 2: Run tests to verify failure**

Run:

```powershell
python -m pytest tests/eval/test_metrics.py -v
```

Expected: FAIL because `metrics.py` does not exist.

- [ ] **Step 3: Implement metrics**

Create `docseg/eval/metrics.py` with:

```python
from __future__ import annotations


def boundary_precision_recall(
    reference: list[int],
    predicted: list[int],
    tolerance: int = 0,
) -> tuple[float, float]:
    matched_reference: set[int] = set()
    true_positive = 0
    for boundary in predicted:
        match = next(
            (
                ref
                for ref in reference
                if ref not in matched_reference and abs(ref - boundary) <= tolerance
            ),
            None,
        )
        if match is not None:
            matched_reference.add(match)
            true_positive += 1
    precision = true_positive / len(predicted) if predicted else 0.0
    recall = true_positive / len(reference) if reference else 0.0
    return precision, recall


def _same_segment(boundaries: set[int], left: int, right: int) -> bool:
    return not any(left < boundary <= right for boundary in boundaries)


def pk(
    reference: list[int],
    predicted: list[int],
    n_units: int,
    window_size: int,
) -> float:
    reference_set = set(reference)
    predicted_set = set(predicted)
    errors = 0
    total = 0
    for left in range(0, max(0, n_units - window_size)):
        right = left + window_size
        if _same_segment(reference_set, left, right) != _same_segment(predicted_set, left, right):
            errors += 1
        total += 1
    return errors / total if total else 0.0


def windiff(
    reference: list[int],
    predicted: list[int],
    n_units: int,
    window_size: int,
) -> float:
    reference_set = set(reference)
    predicted_set = set(predicted)
    errors = 0
    total = 0
    for left in range(0, max(0, n_units - window_size)):
        right = left + window_size
        reference_count = sum(1 for boundary in reference_set if left < boundary <= right)
        predicted_count = sum(1 for boundary in predicted_set if left < boundary <= right)
        if reference_count != predicted_count:
            errors += 1
        total += 1
    return errors / total if total else 0.0
```

- [ ] **Step 4: Run metric tests**

Run:

```powershell
python -m pytest tests/eval/test_metrics.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit metrics when Git is available**

Run:

```powershell
git rev-parse --is-inside-work-tree
```

Expected in this checkout: `fatal: not a git repository`. If the command prints `true`, run:

```powershell
git add docseg/eval/metrics.py tests/eval/test_metrics.py
git commit -m "Add segmentation evaluation metrics"
```

## Task 14: Full Verification And Documentation Sync

**Files:**
- Modify: `docs/superpowers/specs/2026-06-20-document-segmentation-quality-design.md` only if the implementation reveals a design inconsistency.

- [ ] **Step 1: Run the full test suite**

Run:

```powershell
python -m pytest -v
```

Expected: all tests PASS.

- [ ] **Step 2: Run CLI smoke test**

Run:

```powershell
python -m docseg.cli docs\document_splitting.md --format md --test-fake-embedder --no-labels --target-min-tokens 40 --target-max-tokens 120
```

Expected: command exits `0` and prints JSON with a non-empty `segments` array, a `diagnostics` object, and `config.target_min_tokens` equal to `40`.

- [ ] **Step 3: Check plan/spec drift**

Run:

```powershell
rg -n "Document -> Block|coarse|fine|repair|diagnostics|target-min-tokens|Pk|WinDiff" docs\superpowers\specs\2026-06-20-document-segmentation-quality-design.md docseg tests
```

Expected: matches in the spec, implementation package, and tests.

- [ ] **Step 4: Run red-flag scan**

Run:

```powershell
rg -n "TB[D]|TO[DO]|FIX[ME]|placehold[e]r|\?\?\?|implement late[r]|add appropriat[e]|write tests for the abov[e]" docseg tests docs\superpowers\plans\2026-06-20-document-segmentation-quality.md
```

Expected: no matches.

- [ ] **Step 5: Commit final verification when Git is available**

Run:

```powershell
git rev-parse --is-inside-work-tree
```

Expected in this checkout: `fatal: not a git repository`. If the command prints `true`, run:

```powershell
git add pyproject.toml docseg tests docs
git commit -m "Verify document segmentation pipeline"
```

## Self-Review Notes

- Spec coverage: the plan covers hierarchical document schema, block-first ingestion, embeddings, boundary feature scoring, coarse/fine segmentation, repair, labels, diagnostics, CLI config, warnings, and evaluation metrics.
- Scope: the plan builds one CLI package and avoids supervised models, LLM boundary decisions, web deployment, OCR correction, and table reconstruction.
- Type consistency: `Document`, `Block`, `Sentence`, `BoundaryDebug`, `Segment`, `SegmentationResult`, `SegmentationConfig`, and `ScoreWeights` are defined before later tasks use them.
- Risk: default scoring weights will need empirical tuning after fixture data exists. The plan mitigates this with diagnostics, tests, and evaluation metrics.
