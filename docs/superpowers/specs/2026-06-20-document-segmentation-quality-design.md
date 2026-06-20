# Document Segmentation Quality Design

## Purpose

Refine the baseline `docseg` design for higher segmentation quality on
90-900 page documents. The target use case is retrieval-oriented chunks:
topically coherent segments that usually land around 600-1200 tokens, while
still respecting strong document structure and semantic boundaries.

The design remains unsupervised, multilingual, and format-agnostic. It keeps
the baseline idea of embedding-based TextTiling, but replaces the flat
single-pass threshold with hierarchical segmentation, structural priors,
local calibration, and a repair pass.

## Design Goals

- Produce medium-sized RAG chunks that are coherent enough to retrieve and
  cite directly.
- Improve long-document behavior without requiring supervised labels.
- Use available document structure as soft evidence, not as mandatory split
  rules.
- Preserve format-agnostic ingestion while exposing richer metadata to the
  segmenter.
- Make decisions debuggable through confidence scores and boundary reasons.
- Prefer quality over fastest possible runtime; minutes per 900-page document
  are acceptable for the local CLI.

## Architecture

The baseline `Document -> Sentence[]` contract becomes a hierarchical document
model:

```text
Document
  Block[]
    Sentence[]
```

A `Block` is an ordered text unit such as a paragraph, heading, list group,
table text region, slide text region, or page-local text group. Each block
stores:

- normalized text;
- child sentence indexes;
- estimated token count;
- source references such as page, slide, and character offsets when available;
- structural metadata such as heading path, style role, section numbering,
  indentation, font-size hints, layout gap hints, and table/list/caption role;
- extraction-quality flags such as repeated header/footer, page number,
  low-text-density region, or OCR noise.

The pipeline becomes:

```text
ingest
  -> normalize blocks and sentences
  -> embed sentences and derive block embeddings
  -> generate candidate boundaries
  -> coarse segment major regions
  -> fine segment oversized regions
  -> repair size and coherence issues
  -> optional labels
  -> JSON output with diagnostics
```

Downstream segmentation operates primarily over blocks. Sentence ranges remain
available for output and precise reconstruction, but block-level reasoning is
more stable for long documents than a raw sentence stream.

## Ingestion And Normalization

Each format-specific ingester should emit blocks and sentences through the
same contract.

- PDF: preserve page number, paragraph-like text groups, font/layout hints
  when extraction exposes them, repeated header/footer candidates, and table
  or caption-like regions where possible.
- DOCX: preserve paragraphs, tables, heading styles, list levels, and heading
  paths.
- PPTX: preserve slide number, slide title candidates, speaker-note text when
  present in extracted content, and shape ordering.
- HTML: preserve block elements, heading hierarchy, lists, tables, captions,
  and DOM heading path.
- Markdown: preserve heading hierarchy, fenced-code blocks, lists, tables, and
  paragraph boundaries.
- TXT: preserve paragraph breaks, line groups, numbering patterns, and
  repeated page-like markers when detected.

Normalization should remove or flag boilerplate rather than silently mixing it
into semantic context. Repeated headers, footers, page numbers, watermarks,
bibliography markers, and OCR artifacts should contribute less to boundary
decisions.

## Embeddings

Sentence embeddings remain the canonical semantic representation. Block
embeddings are derived from child sentence embeddings, weighted by sentence
token count and optionally downweighted for noisy sentence roles such as
headers, footers, captions, or page numbers.

The default embedding model can remain the baseline multilingual
sentence-transformers model, but the design should allow replacement through
configuration. Embeddings should be computed in batches and cached for the
duration of the run so the coarse pass, fine pass, labels, and diagnostics can
reuse them.

## Candidate Boundary Features

Candidate boundaries are generated at block gaps. Each candidate receives a
feature vector:

- `semantic_valley_depth`: local drop in cosine similarity between left and
  right context windows, normalized within the current region.
- `coherence_gain`: improvement in average within-segment similarity if the
  candidate becomes a boundary.
- `structural_prior`: soft evidence from headings, section numbering, TOC
  matches, page or slide transitions, Markdown/HTML hierarchy, title-like
  font/layout hints, and large whitespace or layout changes.
- `size_prior`: how well the split would move the current segment toward the
  adaptive target range.
- `orphan_penalty`: penalty for producing heading-only, caption-only,
  single-sentence, or otherwise tiny fragments.
- `extraction_noise_penalty`: penalty near repeated headers/footers, page
  numbers, boilerplate, references, and OCR artifacts.

The boundary score is a transparent weighted sum:

```text
boundary_score =
  w_semantic * semantic_valley_depth
+ w_gain     * coherence_gain
+ w_struct   * structural_prior
+ w_size     * size_prior
- w_orphan   * orphan_penalty
- w_noise    * extraction_noise_penalty
```

Weights are configurable. Defaults should be conservative and documented in
the output diagnostics.

## Hierarchical Segmentation

### Coarse Pass

The coarse pass identifies major regions such as chapters, report sections,
slide topics, appendices, or long document parts. It uses larger context
windows, weaker size pressure, and stronger requirements for boundary
confidence. Coarse regions should avoid over-splitting.

Coarse segmentation uses local normalization within rolling or detected
regions, not a single global threshold across the whole document. This matters
because similarity scales differ between introductions, dense technical
sections, tables, appendices, and multilingual passages.

### Fine Pass

Any coarse region above the target range is segmented again. The fine pass uses
smaller windows and stronger size pressure while retaining semantic and
structural evidence. It targets 600-1200 token chunks by default, but the size
prior is adaptive:

- below the lower bound, splitting is discouraged unless the boundary is very
  strong;
- inside the target range, semantic and structural evidence dominate;
- above the upper bound, size pressure increases gradually;
- very large regions are split at the best internal candidate even when the
  boundary confidence is moderate, with a diagnostic warning if quality is
  uncertain.

### Boundary Selection

Within each pass, select boundaries by ranking candidates locally. A candidate
is accepted when its score is high relative to neighboring candidates and the
split improves coherence enough to justify a new segment.

This replaces the baseline's single global adaptive threshold. The baseline
method remains useful as a comparator and fallback: windowed cosine similarity,
valley detection, and threshold-style boundary selection.

## Repair Pass

The repair pass converts initial boundaries into production-ready chunks:

- merge tiny chunks into the neighbor with higher semantic compatibility;
- keep headings with the following body unless enough content exists before
  the next boundary;
- split oversized chunks at the best remaining internal candidate;
- avoid creating chunks dominated by tables, references, footers, captions, or
  boilerplate unless the document truly contains no surrounding body text;
- preserve strong section starts when doing so does not create a poor chunk;
- compute final confidence and boundary reasons.

The repair pass should be deterministic and testable. It should never hide the
fact that a segment is oversized or low-confidence; those conditions are
reported in diagnostics.

## Topic Labels

The baseline BERTopic-style labeling remains optional. Labels should use final
segments, not coarse regions, unless a coarse region is retained as a final
segment. Segment embeddings are mean-pooled from block embeddings and reused.

When there are too few segments for clustering, the fallback remains
per-segment keyword extraction relative to the document corpus. Labels are
secondary to segmentation quality and should not influence boundary placement
in v1.

## Output Schema

Each segment should expose enough metadata for retrieval, citation, and
debugging:

```json
{
  "segment_id": 12,
  "parent_region_id": 3,
  "text": "...",
  "sentence_range": [420, 487],
  "block_range": [91, 108],
  "token_count": 934,
  "start_ref": {
    "page": 42,
    "heading_path": ["Chapter 4", "Risk Model"]
  },
  "end_ref": {
    "page": 46
  },
  "topic_id": 2,
  "topic_label": "credit risk assumptions",
  "topic_keywords": ["credit", "risk", "assumptions"],
  "confidence": 0.82,
  "boundary_before": {
    "confidence": 0.79,
    "reasons": ["semantic_valley", "heading_prior", "target_size"],
    "score_components": {
      "semantic_valley_depth": 0.61,
      "coherence_gain": 0.22,
      "structural_prior": 0.48,
      "size_prior": 0.35,
      "orphan_penalty": 0.00,
      "extraction_noise_penalty": 0.04
    }
  }
}
```

The top-level output should include diagnostics:

- total pages, blocks, sentences, and estimated tokens;
- number of coarse regions and final segments;
- token-count distribution;
- accepted boundary reasons;
- warnings for sparse text, extraction noise, oversized retained segments, and
  low-confidence forced splits;
- segmentation config, scoring weights, and embedding model.

## CLI Configuration

The baseline CLI remains, with additional quality controls:

```text
docseg <input_file> [-o output.json]
  --target-min-tokens INT          default: 600
  --target-max-tokens INT          default: 1200
  --coarse-window-blocks INT       default: auto
  --fine-window-blocks INT         default: auto
  --structure-weight FLOAT         default: 1.0
  --size-weight FLOAT              default: 1.0
  --semantic-weight FLOAT          default: 1.0
  --emit-diagnostics               include detailed candidate/debug output
```

Existing options for device, embedding model, labels, format override, and
minimum segment size still apply. The defaults should favor quality rather
than lowest runtime.

## Error Handling

Ingestion failures remain typed errors handled at the CLI boundary. Empty or
unparseable documents still produce valid JSON with an empty segment list and
a warning.

Additional warnings should be emitted when:

- the document has too little extractable text for reliable segmentation;
- most candidate boundaries are low-confidence;
- repeated headers/footers or OCR noise dominate extraction;
- a segment remains above the target maximum because no acceptable split was
  found;
- a segment was split mainly for size pressure rather than strong topical
  evidence.

## Testing Strategy

Unit tests should cover:

- candidate feature extraction from synthetic embeddings;
- semantic valley and coherence-gain calculations;
- local normalization and boundary ranking;
- structural priors that help but do not force poor splits;
- orphan penalties for heading-only and caption-only chunks;
- repair behavior for tiny chunks, oversized chunks, appendices, references,
  and table-heavy sections;
- multilingual behavior using deterministic fake embeddings or precomputed
  vectors;
- ingestion metadata preservation for page, slide, block, heading, and
  sentence references;
- output schema, diagnostics, confidence values, token counts, and warnings.

An evaluation harness should support:

- manually annotated fixture documents when available;
- `Pk` and `WinDiff`;
- boundary precision and recall within a tolerance window;
- token-size distribution;
- oversized and undersized segment rates;
- comparison against the baseline flat TextTiling/BERT-style algorithm.

The harness should also emit JSONL or CSV boundary-candidate reports for human
inspection.

## Out Of Scope

- Supervised boundary model training.
- LLM-based boundary decisions.
- Web service or API deployment.
- Joint optimization of topic labels and segmentation.
- Perfect table reconstruction or OCR correction.

## Implementation Notes

This design can be implemented incrementally:

1. Add the `Block` model and update ingesters to emit block metadata.
2. Add block embeddings and candidate boundary feature extraction.
3. Implement coarse and fine segmentation with local normalization.
4. Add deterministic repair and diagnostics.
5. Extend tests and evaluation harness.
6. Keep the baseline flat algorithm as a fallback and comparator.

The highest-risk area is tuning default weights without labeled data. The
diagnostics and evaluation harness are therefore part of the design, not
optional tooling.
