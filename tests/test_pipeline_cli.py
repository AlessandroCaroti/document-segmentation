from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from docseg.pipeline import run_pipeline
from docseg.segment.embed import FakeHashEmbedder


def test_pipeline_returns_segments_and_diagnostics(tmp_path: Path) -> None:
    path = tmp_path / "sample.txt"
    path.write_text(
        "Alpha body " * 100 + "\n\n" + "Beta body " * 100,
        encoding="utf-8",
    )

    result = run_pipeline(
        path,
        embedder=FakeHashEmbedder(dim=8),
        labels=False,
        target_min_tokens=40,
        target_max_tokens=120,
    )
    payload = result.to_dict()

    assert payload["source"].endswith("sample.txt")
    assert payload["segments"]
    assert "num_final_segments" in payload["diagnostics"]
    assert payload["segments"][0]["token_count"] > 0


def test_cli_writes_json_with_fake_embedder(tmp_path: Path) -> None:
    path = tmp_path / "sample.txt"
    output = tmp_path / "segments.json"
    path.write_text("Alpha body " * 100, encoding="utf-8")

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "docseg.cli",
            str(path),
            "-o",
            str(output),
            "--test-fake-embedder",
            "--no-labels",
            "--target-min-tokens",
            "40",
            "--target-max-tokens",
            "120",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["segments"]
