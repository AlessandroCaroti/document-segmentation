from pathlib import Path

import pytest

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


def test_markdown_ingestion_preserves_code_lists_and_tables(tmp_path: Path) -> None:
    path = tmp_path / "sample.md"
    path.write_text(
        "# Chapter\n\n"
        "Alpha one.\n\n"
        "```python\nprint('hello')\n```\n\n"
        "- first item\n"
        "- second item\n\n"
        "| Name | Value |\n"
        "| --- | --- |\n"
        "| Alpha | 1 |\n",
        encoding="utf-8",
    )

    document = dispatch(path)

    assert [block.kind for block in document.blocks] == [
        "heading",
        "paragraph",
        "code",
        "list",
        "list",
        "table",
    ]
    assert document.blocks[2].text == "print('hello')"
    assert document.blocks[2].structural == {"language": "python"}
    assert document.blocks[3].text == "first item"
    assert document.blocks[5].text == "Name | Value\nAlpha | 1"
    assert all(block.heading_path == ["Chapter"] for block in document.blocks[1:])


def test_markdown_ingestion_requires_space_after_hashes(tmp_path: Path) -> None:
    path = tmp_path / "sample.md"
    path.write_text("# Chapter\n\n#not a heading", encoding="utf-8")

    document = dispatch(path)

    assert [block.kind for block in document.blocks] == ["heading", "paragraph"]
    assert document.blocks[1].text == "#not a heading"
    assert document.blocks[1].heading_path == ["Chapter"]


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


def test_html_ingestion_does_not_duplicate_nested_blocks(tmp_path: Path) -> None:
    path = tmp_path / "sample.html"
    path.write_text("<ul><li><p>Alpha</p></li></ul>", encoding="utf-8")

    document = dispatch(path)

    assert [block.text for block in document.blocks] == ["Alpha"]
    assert [block.kind for block in document.blocks] == ["paragraph"]


def test_html_ingestion_does_not_duplicate_nested_blocks_through_wrapper(
    tmp_path: Path,
) -> None:
    path = tmp_path / "sample.html"
    path.write_text("<ul><li><div><p>Alpha</p></div></li></ul>", encoding="utf-8")

    document = dispatch(path)

    assert [block.text for block in document.blocks] == ["Alpha"]
    assert [block.kind for block in document.blocks] == ["paragraph"]


def test_html_ingestion_preserves_wrapper_direct_text_around_nested_blocks(
    tmp_path: Path,
) -> None:
    path = tmp_path / "sample.html"
    path.write_text(
        "<li><span>Alpha<ul><li>Beta</li></ul>Gamma</span></li>",
        encoding="utf-8",
    )

    document = dispatch(path)

    assert [block.text for block in document.blocks] == ["Alpha", "Beta", "Gamma"]
    assert [block.kind for block in document.blocks] == ["paragraph", "paragraph", "paragraph"]


def test_html_ingestion_preserves_plain_text_inside_generic_containers(
    tmp_path: Path,
) -> None:
    path = tmp_path / "sample.html"
    path.write_text("<div>Alpha</div>", encoding="utf-8")

    document = dispatch(path)

    assert [block.text for block in document.blocks] == ["Alpha"]
    assert [block.kind for block in document.blocks] == ["paragraph"]


def test_html_ingestion_ignores_head_metadata(tmp_path: Path) -> None:
    path = tmp_path / "sample.html"
    path.write_text(
        "<html><head><title>Doc title</title></head>"
        "<body><h1>Chapter</h1><p>Body text.</p></body></html>",
        encoding="utf-8",
    )

    document = dispatch(path)

    assert [block.text for block in document.blocks] == ["Chapter", "Body text."]
    assert [block.kind for block in document.blocks] == ["heading", "paragraph"]


def test_html_ingestion_ignores_non_visible_body_tags(tmp_path: Path) -> None:
    path = tmp_path / "sample.html"
    path.write_text(
        "<html><body><script>var x = 1;</script><p>Body text.</p></body></html>",
        encoding="utf-8",
    )

    document = dispatch(path)

    assert [block.text for block in document.blocks] == ["Body text."]
    assert [block.kind for block in document.blocks] == ["paragraph"]


@pytest.mark.parametrize(
    "html",
    [
        "<html><body><!-- hidden note --><p>Body text.</p></body></html>",
        "<html><body><?pi hidden note?><p>Body text.</p></body></html>",
    ],
)
def test_html_ingestion_ignores_comments_and_processing_instructions(
    tmp_path: Path,
    html: str,
) -> None:
    path = tmp_path / "sample.html"
    path.write_text(html, encoding="utf-8")

    document = dispatch(path)

    assert [block.text for block in document.blocks] == ["Body text."]
    assert [block.kind for block in document.blocks] == ["paragraph"]


def test_htm_ingestion_uses_html_dispatch(tmp_path: Path) -> None:
    path = tmp_path / "sample.htm"
    path.write_text("<p>Body text.</p>", encoding="utf-8")

    document = dispatch(path)

    assert document.format == "html"
    assert [block.text for block in document.blocks] == ["Body text."]


@pytest.mark.parametrize(
    ("html", "expected_text"),
    [
        ("<p>Alpha <strong>Beta</strong> Gamma</p>", "Alpha Beta Gamma"),
        ("<li>Alpha <span>Beta</span> Gamma</li>", "Alpha Beta Gamma"),
    ],
)
def test_html_ingestion_preserves_inline_markup_within_block_containers(
    tmp_path: Path,
    html: str,
    expected_text: str,
) -> None:
    path = tmp_path / "sample.html"
    path.write_text(html, encoding="utf-8")

    document = dispatch(path)

    assert [block.text for block in document.blocks] == [expected_text]
    assert [block.kind for block in document.blocks] == ["paragraph"]


@pytest.mark.parametrize(
    ("html", "expected_texts"),
    [
        ("<li>Alpha<ul><li>Beta</li></ul></li>", ["Alpha", "Beta"]),
        ("<td>Alpha<p>Beta</p></td>", ["Alpha", "Beta"]),
    ],
)
def test_html_ingestion_preserves_parent_direct_text_in_mixed_content_blocks(
    tmp_path: Path,
    html: str,
    expected_texts: list[str],
) -> None:
    path = tmp_path / "sample.html"
    path.write_text(html, encoding="utf-8")

    document = dispatch(path)

    assert [block.text for block in document.blocks] == expected_texts
