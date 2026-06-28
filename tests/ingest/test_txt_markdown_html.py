from pathlib import Path

import pytest

from docseg.ingest import dispatch


def test_txt_ingestion_groups_blank_line_paragraphs(tmp_path: Path) -> None:
    path = tmp_path / "sample.txt"
    path.write_text("Alpha one.\n\nBeta two.", encoding="utf-8")

    document = dispatch(path)

    assert document.format == "txt"
    assert [block.text for block in document.blocks] == ["Alpha one.", "Beta two."]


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


def test_html_ingestion_preserves_list_table_and_caption_roles(
    tmp_path: Path,
) -> None:
    path = tmp_path / "sample.html"
    path.write_text(
        "<h1>Chapter</h1>"
        "<ul><li>First item.</li></ul>"
        "<table><caption>Metrics</caption>"
        "<tr><th>Name</th><th>Value</th></tr>"
        "<tr><td>Alpha</td><td>1</td></tr>"
        "</table>",
        encoding="utf-8",
    )

    document = dispatch(path)

    assert [block.kind for block in document.blocks] == [
        "heading",
        "list",
        "caption",
        "table",
    ]
    assert document.blocks[1].structural == {
        "html_tag": "li",
        "html_ancestors": ["ul"],
    }
    assert document.blocks[2].structural == {
        "html_tag": "caption",
        "html_ancestors": ["table"],
    }
    assert document.blocks[3].text == "Name | Value\nAlpha | 1"
    assert document.blocks[3].structural == {
        "html_tag": "table",
        "html_ancestors": [],
        "rows": 2,
        "columns": 2,
    }
    assert all(block.heading_path == ["Chapter"] for block in document.blocks[1:])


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
    assert [block.kind for block in document.blocks] == ["paragraph", "list", "paragraph"]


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
    ("html", "expected_text", "expected_kind"),
    [
        ("<p>Alpha <strong>Beta</strong> Gamma</p>", "Alpha Beta Gamma", "paragraph"),
        ("<li>Alpha <span>Beta</span> Gamma</li>", "Alpha Beta Gamma", "list"),
    ],
)
def test_html_ingestion_preserves_inline_markup_within_block_containers(
    tmp_path: Path,
    html: str,
    expected_text: str,
    expected_kind: str,
) -> None:
    path = tmp_path / "sample.html"
    path.write_text(html, encoding="utf-8")

    document = dispatch(path)

    assert [block.text for block in document.blocks] == [expected_text]
    assert [block.kind for block in document.blocks] == [expected_kind]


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
