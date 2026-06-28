# Ingestion Improvements Design

## Purpose

Port the useful document-extraction ideas from
`C:\Users\carot\Software\study-pipeline\study_pipeline\extractor.py` into this
repository without adding new runtime dependencies or changing the shared
`Document -> Block[] -> Sentence[]` contract.

The current repo already has a richer downstream model than `study-pipeline`:
blocks preserve kinds, heading paths, refs, structural metadata, token counts,
and sentence ids. The improvements should therefore focus on better block
classification and structural hints during ingestion.

## Scope

This change covers three focused ingestion improvements:

- TXT: recognize numbered headings, bullet list items, fenced code blocks, and
  source line ranges.
- PDF: classify likely heading lines using font-size hints available from
  `pdfminer.six` layout objects.
- PPTX: keep the current `slide.shapes.title` path and add a fallback for title
  placeholders exposed through `shape.placeholder_format.idx == 0`.

This change does not add PyMuPDF, does not introduce the `ExtractedDoc` or
`SourceUnit` models from `study-pipeline`, and does not change segmentation,
labeling, CLI output, or the public schema.

## TXT Ingestion

Replace the current blank-line-only TXT parser with a line scanner similar in
spirit to the study-pipeline extractor:

- Numbered headings such as `1. Overview`, `1.2 Details`, and `A) Appendix`
  become `kind="heading"` blocks.
- Heading level is derived from the numbering depth and stored as
  `structural["heading_level"]`; detected numbered headings also store
  `structural["numbered_heading"] = True`.
- Heading paths are maintained so later paragraphs, list items, and code blocks
  inherit the active section context.
- Bullet lines starting with `-`, `*`, or `+` become `kind="list"` blocks.
- Triple-backtick fenced blocks become `kind="code"` blocks with preserved line
  breaks.
- All emitted TXT blocks include `refs["line_start"]` and `refs["line_end"]`.

Markdown ingestion already handles headings, lists, tables, and fenced code via
`markdown-it-py`, so this line scanner applies only to `.txt`.

## PDF Ingestion

Keep `pdfminer.six` as the PDF backend. Use `extract_pages()` as today, but
inspect child layout objects down to line and character level when available:

- Gather font sizes from `LTChar` objects across extracted text lines.
- Compute an average font size for the document.
- For each text line, classify it as a heading when its max character size is at
  least `average_size * 1.2` and the normalized line is shorter than 150
  characters.
- Store heading metadata as `structural["font_size"]`,
  `structural["heading_threshold"]`, and the existing bbox/source location
  fields where available.
- Preserve page refs and block order.
- If character-level font data is unavailable for a container, fall back to the
  existing paragraph-style container extraction.

Detected PDF headings use `kind="heading"` and update a flat heading path for
following blocks. PDF font headings are layout hints, not guaranteed document
truth, so the threshold remains conservative and deterministic.

## PPTX Ingestion

The current PPTX ingester already uses `slide.shapes.title` and assigns slide
title text as a heading. Add a fallback for decks where the title placeholder is
not returned by `slide.shapes.title`:

- Iterate slide shapes.
- For each text shape, safely inspect placeholder metadata.
- Treat a shape as the slide title when `shape.is_placeholder` is true and
  `shape.placeholder_format.idx == 0`.
- Store `structural["is_slide_title"] = True` for title headings and
  `False` for body shapes, alongside `shape_index`.
- Avoid emitting the same shape twice when the title was found through either
  path.

## Error Handling

The existing ingestion dispatcher and `IngestionError` behavior stay unchanged.
The new parsing logic must gracefully handle missing optional attributes on fake
or older library objects by falling back to paragraph/body extraction.

## Testing

Add focused tests for:

- TXT numbered headings, inherited heading paths, list items, fenced code, and
  line refs.
- PDF font-size heading detection using monkeypatched `pdfminer.six` layout
  objects with fake `LTTextContainer` and `LTChar`-like children.
- PDF fallback behavior when only container text and bbox metadata are present.
- PPTX placeholder-title fallback when `slide.shapes.title` is `None`.

Run the existing pytest suite after implementation. The tests should not require
network access or real model downloads.
