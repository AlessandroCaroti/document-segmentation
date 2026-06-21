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
        if format_name in {"html", "htm"}:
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

    raise IngestionError(source, ValueError(f"Unsupported format: {format_name}"))
