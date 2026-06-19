"""Shared test fixtures."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session", autouse=True)
def ensure_fixtures():
    """Make sure synthetic demo data exists before tests that read it run."""
    if not (ROOT / "data" / "sample_jd.md").exists():
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "generate_fixtures.py")], check=True
        )


@pytest.fixture
def resumes_dir() -> Path:
    return ROOT / "data" / "resumes"
