from __future__ import annotations

import os
import tempfile
from pathlib import Path

_temp_dir = tempfile.TemporaryDirectory(prefix="document-segmentation-pytest-")


def pytest_configure() -> None:
    temp_root = Path(_temp_dir.name)
    os.environ["TMP"] = str(temp_root)
    os.environ["TEMP"] = str(temp_root)
    tempfile.tempdir = str(temp_root)


def pytest_unconfigure() -> None:
    tempfile.tempdir = None
    _temp_dir.cleanup()
