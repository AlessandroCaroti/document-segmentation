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


def test_pptx_ingest_uses_title_placeholder_and_inherits_heading_path(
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
        {"shape_index": 1},
        {"shape_index": 0},
        {"shape_index": 2},
    ]
