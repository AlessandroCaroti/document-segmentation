import sys
import types

from docseg.ingest import docx, pdf, pptx
from docseg.ingest.docx import style_to_heading_level
from docseg.ingest.pdf import raw_pdf_blocks_to_document
from docseg.ingest.pptx import raw_slide_blocks_to_document


def test_raw_pdf_blocks_to_document_preserves_page_refs() -> None:
    document = raw_pdf_blocks_to_document(
        "sample.pdf",
        [
            {
                "text": "Page one paragraph.",
                "kind": "paragraph",
                "refs": {"page": 1},
                "heading_path": [],
            },
            {
                "text": "Page two paragraph.",
                "kind": "paragraph",
                "refs": {"page": 2},
                "heading_path": [],
            },
        ],
    )

    assert document.format == "pdf"
    assert [block.refs for block in document.blocks] == [{"page": 1}, {"page": 2}]


def test_style_to_heading_level_matches_heading_names_case_insensitively() -> None:
    assert style_to_heading_level("Heading 1") == 1
    assert style_to_heading_level("heading 3") == 3
    assert style_to_heading_level("Normal") is None


def test_raw_slide_blocks_to_document_preserves_slide_refs_and_kind() -> None:
    document = raw_slide_blocks_to_document(
        "slides.pptx",
        [
            {
                "text": "Intro",
                "kind": "heading",
                "refs": {"slide": 1},
                "heading_path": ["Intro"],
                "structural": {"shape_index": 0},
            },
            {
                "text": "Agenda details.",
                "kind": "paragraph",
                "refs": {"slide": 1},
                "heading_path": [],
                "structural": {"shape_index": 1},
            },
        ],
    )

    assert document.format == "pptx"
    assert [block.refs for block in document.blocks] == [{"slide": 1}, {"slide": 1}]
    assert [block.kind for block in document.blocks] == ["heading", "paragraph"]


def test_pdf_ingest_preserves_page_refs_and_bbox_metadata(monkeypatch) -> None:
    class FakeTextContainer:
        def __init__(self, text: str, bbox: tuple[float, float, float, float]) -> None:
            self._text = text
            self.bbox = bbox

        def get_text(self) -> str:
            return self._text

    fake_high_level = types.ModuleType("pdfminer.high_level")
    fake_layout = types.ModuleType("pdfminer.layout")
    fake_layout.LTTextContainer = FakeTextContainer

    def fake_extract_pages(_path: str):
        yield [
            FakeTextContainer(" Alpha one. ", (1, 2.5, 3, 4)),
            object(),
        ]
        yield [
            FakeTextContainer("   ", (5, 6, 7, 8)),
            FakeTextContainer("Beta two.", (9, 10, 11.25, 12)),
        ]

    fake_high_level.extract_pages = fake_extract_pages
    monkeypatch.setitem(sys.modules, "pdfminer", types.ModuleType("pdfminer"))
    monkeypatch.setitem(sys.modules, "pdfminer.high_level", fake_high_level)
    monkeypatch.setitem(sys.modules, "pdfminer.layout", fake_layout)

    document = pdf.ingest("sample.pdf")

    assert [block.text for block in document.blocks] == ["Alpha one.", "Beta two."]
    assert [block.refs for block in document.blocks] == [{"page": 1}, {"page": 2}]
    assert [block.structural for block in document.blocks] == [
        {"bbox": (1.0, 2.5, 3.0, 4.0)},
        {"bbox": (9.0, 10.0, 11.25, 12.0)},
    ]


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


def test_docx_ingest_preserves_heading_stack_and_style_metadata(monkeypatch) -> None:
    class FakeStyle:
        def __init__(self, name: str) -> None:
            self.name = name

    class FakeParagraph:
        def __init__(self, text: str, style_name: str) -> None:
            self.text = text
            self.style = FakeStyle(style_name)

    class FakeDocument:
        def __init__(self) -> None:
            self.paragraphs = [
                FakeParagraph("Chapter", "Heading 1"),
                FakeParagraph("Overview", "Heading 2"),
                FakeParagraph("Body text.", "Normal"),
                FakeParagraph("Appendix", "heading 2"),
                FakeParagraph("Appendix body.", "Body Text"),
            ]

    fake_docx = types.ModuleType("docx")
    fake_docx.Document = lambda _path: FakeDocument()
    monkeypatch.setitem(sys.modules, "docx", fake_docx)

    document = docx.ingest("sample.docx")

    assert [block.kind for block in document.blocks] == [
        "heading",
        "heading",
        "paragraph",
        "heading",
        "paragraph",
    ]
    assert [block.heading_path for block in document.blocks] == [
        ["Chapter"],
        ["Chapter", "Overview"],
        ["Chapter", "Overview"],
        ["Chapter", "Appendix"],
        ["Chapter", "Appendix"],
    ]
    assert document.blocks[0].structural == {
        "heading_level": 1,
        "style": "Heading 1",
    }
    assert document.blocks[2].structural == {"style": "Normal"}
    assert document.blocks[3].structural == {
        "heading_level": 2,
        "style": "heading 2",
    }


def test_docx_ingest_preserves_tables_and_list_levels(monkeypatch) -> None:
    class FakeStyle:
        def __init__(self, name: str) -> None:
            self.name = name

    class FakeParagraphFormat:
        def __init__(self, left_indent=None) -> None:
            self.left_indent = left_indent

    class FakeParagraph:
        def __init__(
            self,
            text: str,
            style_name: str,
            left_indent=None,
        ) -> None:
            self.text = text
            self.style = FakeStyle(style_name)
            self.paragraph_format = FakeParagraphFormat(left_indent)

    class FakeCell:
        def __init__(self, text: str) -> None:
            self.text = text

    class FakeRow:
        def __init__(self, values: list[str]) -> None:
            self.cells = [FakeCell(value) for value in values]

    class FakeTable:
        def __init__(self) -> None:
            self.rows = [
                FakeRow(["Name", "Value"]),
                FakeRow(["Alpha", "1"]),
            ]

    class FakeDocument:
        def __init__(self) -> None:
            self.paragraphs = [
                FakeParagraph("Chapter", "Heading 1"),
                FakeParagraph("First item", "List Bullet"),
                FakeParagraph("Nested item", "List Bullet 2", left_indent=720000),
            ]
            self.tables = [FakeTable()]

    fake_docx = types.ModuleType("docx")
    fake_docx.Document = lambda _path: FakeDocument()
    monkeypatch.setitem(sys.modules, "docx", fake_docx)

    document = docx.ingest("sample.docx")

    assert [block.kind for block in document.blocks] == [
        "heading",
        "list",
        "list",
        "table",
    ]
    assert document.blocks[1].structural == {"style": "List Bullet", "list_level": 1}
    assert document.blocks[2].structural == {"style": "List Bullet 2", "list_level": 2}
    assert document.blocks[3].text == "Name | Value\nAlpha | 1"
    assert document.blocks[3].structural == {"table_index": 0, "rows": 2, "columns": 2}
    assert all(block.heading_path == ["Chapter"] for block in document.blocks)


def test_docx_ingest_preserves_interleaved_table_order_and_heading_context(
    monkeypatch,
) -> None:
    class FakeStyle:
        def __init__(self, name: str) -> None:
            self.name = name

    class FakeParagraph:
        def __init__(self, text: str, style_name: str) -> None:
            self.text = text
            self.style = FakeStyle(style_name)

    class FakeCell:
        def __init__(self, text: str) -> None:
            self.text = text

    class FakeRow:
        def __init__(self, values: list[str]) -> None:
            self.cells = [FakeCell(value) for value in values]

    class FakeTable:
        def __init__(self, values: list[list[str]]) -> None:
            self.rows = [FakeRow(row) for row in values]

    first_table = FakeTable([["Section A value"]])
    second_table = FakeTable([["Section B value"]])

    class FakeDocument:
        def __init__(self) -> None:
            self.paragraphs = [
                FakeParagraph("Section A", "Heading 1"),
                FakeParagraph("Section B", "Heading 1"),
            ]
            self.tables = [first_table, second_table]

        def iter_inner_content(self):
            yield self.paragraphs[0]
            yield first_table
            yield self.paragraphs[1]
            yield second_table

    fake_docx = types.ModuleType("docx")
    fake_docx.Document = lambda _path: FakeDocument()
    monkeypatch.setitem(sys.modules, "docx", fake_docx)

    document = docx.ingest("sample.docx")

    assert [block.text for block in document.blocks] == [
        "Section A",
        "Section A value",
        "Section B",
        "Section B value",
    ]
    assert [block.kind for block in document.blocks] == [
        "heading",
        "table",
        "heading",
        "table",
    ]
    assert document.blocks[1].heading_path == ["Section A"]
    assert document.blocks[3].heading_path == ["Section B"]


def test_pptx_ingest_uses_title_shape_and_inherits_heading_path(
    monkeypatch,
) -> None:
    class FakeShape:
        def __init__(self, text: str, has_text_frame: bool = True) -> None:
            self.text = text
            self.has_text_frame = has_text_frame

    class FakeShapes:
        def __init__(self, shapes: list[FakeShape], title: FakeShape | None) -> None:
            self._shapes = shapes
            self.title = title

        def __iter__(self):
            return iter(self._shapes)

    class FakeSlide:
        def __init__(self, shapes: FakeShapes) -> None:
            self.shapes = shapes

    class FakePresentation:
        def __init__(self) -> None:
            title_shape = FakeShape("Deck title")
            self.slides = [
                FakeSlide(
                    FakeShapes(
                        [
                            FakeShape("Body first"),
                            title_shape,
                            FakeShape("Body second"),
                        ],
                        title=title_shape,
                    )
                )
            ]

    fake_pptx = types.ModuleType("pptx")
    fake_pptx.Presentation = lambda _path: FakePresentation()
    monkeypatch.setitem(sys.modules, "pptx", fake_pptx)

    document = pptx.ingest("slides.pptx")

    assert [block.text for block in document.blocks] == [
        "Deck title",
        "Body first",
        "Body second",
    ]
    assert [block.kind for block in document.blocks] == [
        "heading",
        "paragraph",
        "paragraph",
    ]
    assert [block.heading_path for block in document.blocks] == [
        ["Deck title"],
        ["Deck title"],
        ["Deck title"],
    ]
    assert [block.structural for block in document.blocks] == [
        {"shape_index": 1, "is_slide_title": True},
        {"shape_index": 0, "is_slide_title": False},
        {"shape_index": 2, "is_slide_title": False},
    ]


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
