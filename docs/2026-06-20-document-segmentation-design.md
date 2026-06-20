# Document Segmentation Pipeline — Design Spec

## Goal

A CLI tool, `docseg`, that takes any document (PDF, DOCX, PPTX, TXT, MD, HTML) and
splits it into topically coherent sections without supervision, with optional
human-readable topic labels per section. Multilingual. No assumption about
document length (single page to ~900 pages).

## Architecture

```
docseg/
  ingest/
    common.py       # Document, Sentence dataclasses; shared sentence splitter
    pdf.py  docx.py  pptx.py  html.py  markdown.py  txt.py
    __init__.py      # dispatch(path, format_override=None) -> Document
  segment/
    embed.py         # sentence-transformers wrapper; device cpu/cuda/auto
    boundaries.py     # generic windowed cosine-similarity + adaptive-threshold
                       # valley detection
  label/
    topics.py         # BERTopic over precomputed embeddings, c-TF-IDF labels,
                       # small-doc fallback
  pipeline.py          # orchestrates the four stages
  schema.py            # output dataclasses + JSON serialization
  cli.py                # argparse entry point
tests/
```

Every ingestion module converges on one shared contract: a `Document` is a list
of `Sentence` objects (text plus structural metadata — page number for PDF,
slide number for PPTX, heading path for DOCX/MD/HTML) plus source fields
(`path`, `format`). Everything downstream — embedding, segmentation, labeling
— only ever sees this representation, so adding a new input format later means
writing one new ingestion module; nothing else changes.

The segmentation function is generic over "any sequence of embedded units" and
has no knowledge of documents, formats, or files. This is a deliberate
decision to leave a clean extension path to hierarchical (coarse-then-fine)
segmentation later — call the same function recursively on sub-ranges —
without needing v1 to implement that complexity. Flat single-pass over
sentences is computationally sufficient at 900-page scale (boundary detection
is linear in sentence count); hierarchical segmentation would improve
boundary *quality* on documents with strong multi-scale structure (chapters
vs. sub-topics) but is out of scope for v1.

## Data Flow

1. CLI parses args.
2. `ingest.dispatch(path)` → `Document` (sentences + structural metadata).
3. `segment.embed()` → sentence embeddings (model and device configurable).
4. `segment.find_boundaries()` → list of `(start, end)` sentence ranges.
5. `label.assign_topics()` → topic id/label/keywords per segment (skippable).
6. `schema.serialize()` → JSON written to stdout or `-o` file.

## Ingestion

| Format | Library | Notes |
|---|---|---|
| PDF | `pdfminer.six` | page number attached per sentence |
| DOCX | `python-docx` | heading path attached per sentence |
| PPTX | `python-pptx` | slide number attached per sentence |
| HTML | `BeautifulSoup` | block-level structure preserved as heading hints |
| MD | `markdown-it-py` | `#`/`##` headings as structural hints |
| TXT | stdlib | no structural metadata beyond line breaks |

Sentence splitting uses spaCy's rule-based multilingual sentencizer
(`xx_sent_ud_sm`), not per-language statistical models — this avoids needing
to download and maintain dozens of language-specific models for a tool whose
input language mix isn't known in advance. Format is auto-detected from file
extension, overridable via `--format`.

## Segmentation Algorithm

Input: a sequence of sentence embeddings. Output: list of `(start, end)`
sentence-index ranges.

1. **Windowing** — slide a window of `window_size` sentences (stride 1) over
   the sequence; mean-pool embeddings inside each window.
2. **Similarity scoring** — at each gap between sentence *i* and *i+1*,
   compute cosine similarity between the window ending at *i* and the window
   starting at *i+1*. One score per gap.
3. **Smoothing** — light moving average over the similarity sequence to
   suppress single-gap jitter.
4. **Valley detection with depth scores** — for each local minimum, depth =
   (left peak − valley) + (right peak − valley). This measures how sharp the
   drop is, not just how low the absolute similarity is, which matters
   because "similar" is not on a fixed scale across documents or languages.
5. **Adaptive thresholding** — keep valleys whose depth exceeds
   `mean(depths) − threshold_std × stdev(depths)`. Self-calibrates per
   document; no global similarity threshold to tune.

`min_segment_sentences` merges any boundary that would create a segment
smaller than the floor into its neighbor: an undersized segment merges
forward into the following segment, unless it is the last segment in the
document, in which case it merges backward into the preceding one.

Edge case: if the document has fewer sentences than `window_size`, skip
boundary detection and return the whole document as one segment.

Signature: `find_boundaries(embeddings, window_size, threshold_std,
min_segment_sentences) -> list[tuple[int, int]]`. Pure function over arrays —
no file or document awareness — by design, for reuse and testability.

## Topic Labeling

Reuses the mean-pooled segment embeddings already computed during
segmentation (not recomputed).

- **Primary path** (`num_segments >= min_segments_for_clustering`, default
  10): BERTopic clusters segment embeddings via HDBSCAN, then derives labels
  via class-based TF-IDF over segment texts per cluster. `topic_keywords` =
  top-weighted terms; `topic_label` = top 2-3 keywords joined (BERTopic
  itself doesn't produce prose labels). `topic_id` is `-1` for HDBSCAN
  noise/outlier segments — they still get a fallback keyword label via
  per-segment TF-IDF, just no shared cluster.
- **Fallback path** (below the threshold): clustering is skipped entirely.
  Each segment gets its own label via class-based TF-IDF computed against the
  whole document as corpus (distinctive terms for that segment relative to
  the rest of the doc). `topic_id` is `null` in this mode, distinguishing "no
  clustering attempted" from "clustering attempted, this segment was noise."
- Skippable entirely via `--no-labels`.

Embedding-based clustering (rather than a bag-of-words LDA) is the chosen
approach specifically because it reuses already-computed embeddings and
handles multilingual documents correctly — bag-of-words vocab doesn't overlap
across languages (e.g. Italian and Japanese), so LDA over raw text would
effectively segment by language rather than topic on multilingual input.

## Output Schema

```json
{
  "source": "report.pdf",
  "format": "pdf",
  "num_sentences": 18432,
  "config": {
    "embedding_model": "paraphrase-multilingual-MiniLM-L12-v2",
    "device": "cpu",
    "window_size": 5,
    "threshold_std": 1.0
  },
  "warning": null,
  "segments": [
    {
      "segment_id": 0,
      "text": "...",
      "sentence_range": [0, 42],
      "start_ref": {"page": 1},
      "end_ref": {"page": 3},
      "topic_id": 4,
      "topic_label": "Quarterly Revenue Growth",
      "topic_keywords": ["revenue", "growth", "quarter"]
    }
  ]
}
```

An empty document (zero extractable sentences) produces valid JSON with an
empty `segments` list and a non-null `warning` field, not a crash.

## CLI Surface

```
docseg <input_file> [-o output.json]
  --device {cpu,cuda,auto}              default: auto
  --embedding-model NAME                default: paraphrase-multilingual-MiniLM-L12-v2
  --window-size INT                     default: 5
  --threshold-std FLOAT                 default: 1.0
  --min-segment-sentences INT           default: 3
  --no-labels                           skip topic labeling stage entirely
  --min-segments-for-clustering INT     default: 10
  --format {pdf,docx,pptx,html,md,txt}  override auto-detection from extension
```

## Error Handling

- Ingestion failures (corrupt file, password-protected PDF, unsupported
  sub-format) raise a typed `IngestionError(path, cause)`, caught at the CLI
  boundary and reported as a clean message with non-zero exit — not a raw
  stack trace.
- Empty/unparseable documents produce valid JSON output (empty `segments`,
  populated `warning`) rather than crashing.

## Testing & Environment Note

The development sandbox used for this design conversation has no outbound
network access, so sentence-transformers/BERTopic model downloads can't be
exercised there. Testing strategy: unit tests for `find_boundaries()` and the
TF-IDF/labeling logic run against synthetic embeddings/precomputed vectors
(no network needed); ingestion module tests run against small sample files
per format; full end-to-end runs (real model downloads) need to happen in an
environment with network access. This should be confirmed/adjusted once we
move to implementation.

## Out of Scope (v1)

- Hierarchical/recursive segmentation (left as a future extension point, not
  implemented now).
- Web service / API endpoint usage (CLI only).
- Plugin registry for third-party format/labeler extensions.
