# document-segmentation

`document-segmentation` is a Python CLI for splitting documents into coherent segments and exporting the result as JSON.

The current implementation ingests documents into normalized text blocks, embeds those blocks with `sentence-transformers`, applies hierarchical boundary scoring plus repair passes, and optionally adds lightweight keyword labels to each segment.

## Status

This repository contains a working Python package and test suite. It is not just a design-doc repository anymore.

Implemented today:

- CLI entry point: `docseg`
- Ingestion for `txt`, `md`, `html`, `pdf`, `docx`, and `pptx`
- Shared document schema with block, sentence, and segment metadata
- Block embedding with `sentence-transformers`
- Hierarchical segmentation with structural and size-aware scoring
- Segment repair for tiny spans and oversized spans
- Optional keyword-based topic labels
- Pytest coverage for ingestion, segmentation, pipeline, schema, and eval helpers

## Repository Layout

```text
docseg/
  ingest/    Input normalization for each supported format
  segment/   Embedding, scoring features, hierarchical splitting, repair
  label/     Optional segment keyword labels
  eval/      Evaluation metrics
  cli.py     Command-line entry point
  pipeline.py
  schema.py
tests/       Pytest suite
docs/        Design notes, specs, and reference material
```

## How It Works

### 1. Ingestion

Each input format is normalized into a shared `Document` structure:

- `Document.blocks`: block-level units such as paragraphs, headings, lists, tables, and code fences
- `Document.sentences`: sentence-level units derived from block text
- Structural metadata such as page numbers, slide numbers, heading paths, table shape, and HTML tag context

Format-specific behavior includes:

- `txt`: blank-line separated paragraphs
- `md`: headings, lists, fenced code blocks, and tables
- `html`: headings, paragraphs, lists, captions, and tables with ancestor-tag metadata
- `pdf`: text containers with page references and bounding boxes
- `docx`: headings, paragraphs, lists, and tables
- `pptx`: title shape as heading plus slide text blocks

### 2. Embedding

Sentence embeddings are generated with `sentence-transformers`, then pooled into block embeddings using token-count weighting.

For tests, the codebase also includes a deterministic `FakeHashEmbedder` so pipeline tests do not depend on model downloads.

### 3. Segmentation

Segmentation is block-based, not sentence-range valley detection as described in the older design document.

The current algorithm:

- Scores candidate boundaries across block gaps
- Combines semantic, coherence-gain, structural, size, orphan, and noise signals
- Performs a coarse split, then recursively refines regions
- Targets segment sizes using token ranges instead of a fixed sentence count

Default targets from `SegmentationConfig`:

- `target_min_tokens=600`
- `target_max_tokens=1200`
- `min_segment_tokens=120`

### 4. Repair

After initial splitting, a repair pass:

- Merges tiny or heading-only spans into neighboring segments
- Re-splits oversized spans when a balanced internal boundary is available
- Records boundary diagnostics and warnings for unsplit oversized regions

### 5. Labeling

If labels are enabled, each segment gets lightweight keyword labels derived from token frequency.

Current label fields:

- `topic_id`
- `topic_label`
- `topic_keywords`

## Installation

Python 3.11+ is required.

```bash
pip install -e .
```

For development:

```bash
pip install -e .[dev]
```

The package currently declares these main runtime dependencies:

- `numpy`
- `pdfminer.six`
- `python-docx`
- `python-pptx`
- `beautifulsoup4`
- `markdown-it-py`
- `sentence-transformers`

## CLI Usage

Basic usage:

```bash
docseg input.pdf -o output.json
```

Or with the module entry point:

```bash
python -m docseg.cli input.pdf -o output.json
```

Current CLI options:

```text
docseg <input_file> [-o output.json]
  --format {pdf,docx,pptx,html,md,txt}
  --target-min-tokens INT
  --target-max-tokens INT
  --no-labels
```

There is also an internal `--test-fake-embedder` flag used by tests; it is intentionally hidden from normal help output.

## Output Shape

The CLI writes JSON with this top-level structure:

```json
{
  "source": "input.pdf",
  "format": "pdf",
  "num_sentences": 123,
  "config": {},
  "warning": null,
  "diagnostics": {},
  "segments": []
}
```

Each segment includes:

- `segment_id`
- `parent_region_id`
- `text`
- `sentence_range`
- `block_range`
- `token_count`
- `start_ref`
- `end_ref`
- `confidence`
- `boundary_before`
- `topic_id`
- `topic_label`
- `topic_keywords`

## Testing

Run the test suite with:

```bash
python -m pytest
```

The tests cover:

- Ingestion behavior and structural metadata preservation
- Embedding helpers
- Boundary features and repair behavior
- Hierarchical segmentation
- Pipeline and CLI smoke tests
- Schema serialization
- Evaluation metrics

## Known Constraints

- Real embedding runs depend on `sentence-transformers` and its model/runtime requirements.
- PDF ingestion currently operates on extracted text containers from `pdfminer.six`; scanned PDFs without usable text extraction are not specially handled.
- Topic labels are currently simple keyword labels, not clustered topics.
- The design documents in `docs/` describe earlier and broader plans; the code in `docseg/` is the source of truth for current behavior.

## Development Notes

- Coding and repository conventions are documented in [AGENTS.md](/C:/Users/carot/Software/document-segmentation/AGENTS.md).
- The package metadata in [pyproject.toml](/C:/Users/carot/Software/document-segmentation/pyproject.toml) still points `project.readme` at the design spec. If you want packaging metadata to use this file instead, update that field to `README.md`.
