# Repository Guidelines

## Project Structure & Module Organization

This repository is currently design-document focused. Keep project notes, research summaries, and specs in `docs/`; use date-prefixed filenames for time-bound design work, for example `docs/2026-06-20-document-segmentation-design.md`. Research papers and other supporting assets also belong in `docs/`.

The intended implementation layout is documented as a Python CLI package:

- `docseg/ingest/` for PDF, DOCX, PPTX, HTML, Markdown, and TXT normalization.
- `docseg/segment/` for embeddings, boundary detection, and repair logic.
- `docseg/label/` for optional topic labels.
- `docseg/pipeline.py`, `docseg/schema.py`, and `docseg/cli.py` for orchestration, output, and the command-line entry point.
- `tests/` for pytest coverage mirroring the package structure.

## Build, Test, and Development Commands

No package manifest or build script is committed yet. Until one exists, use lightweight repository checks:

- `rg --files` lists tracked project files and helps verify expected layout.
- `Get-Content docs\2026-06-20-document-segmentation-design.md` reviews the baseline architecture.
- `python -m pytest` should be the standard test command once `tests/` is added.
- `python -m docseg input.pdf -o output.json` is the expected CLI shape once the package exists.

## Coding Style & Naming Conventions

Use Python with 4-space indentation, type hints, and small modules organized by pipeline stage. Prefer dataclasses for shared contracts such as `Document`, `Block`, `Sentence`, and serialized segment output. Keep segmentation functions pure where practical: pass embeddings and configuration in, return boundaries or diagnostics out. Use snake_case for modules, functions, variables, and JSON fields.

## Documentation Lookup

- For any technical question about software behavior, APIs, setup, versions, migrations, or troubleshooting, use Context7 first.
- Resolve the relevant library or product in Context7, query the current documentation, and base the answer on retrieved docs instead of memory.
- Do not answer from memory when the question depends on documentation that may have changed; check Context7 before responding.
- If Context7 has no relevant match, say so explicitly and fall back to the nearest official source or repository code.

## Testing Guidelines

Use pytest. Mirror implementation modules with focused tests such as `tests/segment/test_boundaries.py` and `tests/ingest/test_markdown.py`. Cover edge cases called out in the specs: short documents, multilingual text, noisy boilerplate, minimum segment sizes, structural metadata, and deterministic JSON serialization. Add small fixture documents under `tests/fixtures/`; avoid large PDFs unless they are essential.

## Commit & Pull Request Guidelines

No readable Git history is available in this checkout, so use concise imperative commit subjects, for example `Add boundary repair tests`. Pull requests should include a short purpose statement, a summary of behavioral changes, test results, and links to relevant docs or issues. Include sample CLI output or screenshots only when they clarify user-facing behavior.

## Security & Configuration Tips

Do not commit private documents, extracted customer text, model caches, virtual environments, or generated outputs. Keep dependency caches and local model downloads outside the repository. When adding configuration, provide safe defaults and document any environment variables in the relevant design or README file.
