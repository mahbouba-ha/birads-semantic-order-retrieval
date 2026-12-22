"""Shared paths for the tests. Fast tests need numpy, pandas, scikit-learn, PyYAML and pytest; no images, no network."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="session")
def root():
    return ROOT


@pytest.fixture(scope="session")
def attempt(root):
    conf = root / "results" / "real" / "confirmatory"
    if not (conf / "UNBLINDING_RECORD.json").exists():
        pytest.skip("no confirmatory evaluation in this checkout")
    return sorted(conf.glob("attempt_*"), key=lambda p: int(p.name.split("_")[1]))[-1]
