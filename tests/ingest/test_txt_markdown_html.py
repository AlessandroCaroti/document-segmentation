from pathlib import Path

from docseg.ingest import dispatch


def test_txt_ingestion_groups_blank_line_paragraphs(tmp_path: Path) -> None:
    path = tmp_path / "sample.txt"
    path.write_text("Alpha one.\n\nBeta two.", encoding="utf-8")

    document = dispatch(path)

    assert document.format == "txt"
    assert [block.text for block in document.blocks] == ["Alpha one.", "Beta two."]


def test_markdown_ingestion_preserves_heading_path(tmp_path: Path) -> None:
    path = tmp_path / "sample.md"
    path.write_text("# Chapter\n\nAlpha one.\n\n## Detail\n\nBeta two.", encoding="utf-8")

    document = dispatch(path)

    assert document.blocks[0].kind == "heading"
    assert document.blocks[1].heading_path == ["Chapter"]
    assert document.blocks[3].heading_path == ["Chapter", "Detail"]


def test_html_ingestion_preserves_heading_path(tmp_path: Path) -> None:
    path = tmp_path / "sample.html"
    path.write_text(
        "<h1>Chapter</h1><p>Alpha one.</p><h2>Detail</h2><p>Beta two.</p>",
        encoding="utf-8",
    )

    document = dispatch(path)

    assert document.blocks[0].kind == "heading"
    assert document.blocks[1].heading_path == ["Chapter"]
    assert document.blocks[3].heading_path == ["Chapter", "Detail"]
