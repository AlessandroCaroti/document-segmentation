# How To Split A Document

This project splits an input document into coherent segments and writes the result as JSON.

## Example

If you have a plain text file like `report.txt`:

```text
Introduction

This report explains the quarterly results. Revenue increased in the second half of the year.

Operations

The operations team reduced processing time and improved reliability.

Conclusion

The business ended the year with stronger margins and better throughput.
```

Run the splitter with the CLI:

```bash
python -m docseg.cli report.txt --no-labels -o segments.json
```

The output is JSON with one entry per segment. A simplified example looks like this:

```json
{
  "source": "report.txt",
  "format": "txt",
  "num_sentences": 5,
  "segments": [
    {
      "segment_id": 0,
      "text": "Introduction\n\nThis report explains the quarterly results. Revenue increased in the second half of the year.",
      "sentence_range": [0, 2],
      "block_range": [0, 2],
      "token_count": 18
    },
    {
      "segment_id": 1,
      "text": "Operations\n\nThe operations team reduced processing time and improved reliability.",
      "sentence_range": [2, 4],
      "block_range": [2, 4],
      "token_count": 13
    },
    {
      "segment_id": 2,
      "text": "Conclusion\n\nThe business ended the year with stronger margins and better throughput.",
      "sentence_range": [4, 5],
      "block_range": [4, 5],
      "token_count": 12
    }
  ]
}
```

## Notes

- Use `--format` if the file extension is not enough for auto-detection.
- Use `--target-min-tokens` and `--target-max-tokens` to make segments smaller or larger.
- Add `--no-labels` if you only want the split, not topic labels.