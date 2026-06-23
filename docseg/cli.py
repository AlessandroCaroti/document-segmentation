from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from docseg.ingest import IngestionError
from docseg.pipeline import run_pipeline
from docseg.segment.embed import FakeHashEmbedder


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="docseg")
    parser.add_argument("input_file")
    parser.add_argument("-o", "--output")
    parser.add_argument(
        "--format",
        choices=["pdf", "docx", "pptx", "html", "md", "txt"],
    )
    parser.add_argument("--target-min-tokens", type=int, default=600)
    parser.add_argument("--target-max-tokens", type=int, default=1200)
    parser.add_argument("--no-labels", action="store_true")
    parser.add_argument(
        "--test-fake-embedder",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    embedder = FakeHashEmbedder() if args.test_fake_embedder else None

    try:
        result = run_pipeline(
            args.input_file,
            format_override=args.format,
            embedder=embedder,
            labels=not args.no_labels,
            target_min_tokens=args.target_min_tokens,
            target_max_tokens=args.target_max_tokens,
        )
    except IngestionError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    payload = json.dumps(result.to_dict(), ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
