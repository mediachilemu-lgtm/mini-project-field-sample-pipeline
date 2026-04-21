"""Project-level pytest fixtures.

This repo runs in an environment where pytest's built-in tmp_path fixture can
fail on Windows while creating or cleaning its managed temp directories.
Provide a small local replacement so tests that only need a writable scratch
path can still run reliably.
"""

from pathlib import Path
import shutil
from uuid import uuid4

import pytest


@pytest.fixture
def tmp_path():
    """Return a writable temporary directory inside the project's output dir."""
    base_dir = Path(__file__).resolve().parent / "output" / "tmp_pytest"
    base_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = base_dir / f"case_{uuid4().hex[:8]}"
    temp_dir.mkdir(parents=True, exist_ok=False)
    try:
        yield temp_dir
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
