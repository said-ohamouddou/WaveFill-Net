import json
import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TESTS))


@pytest.fixture(scope="session")
def ref_fingerprint():
    """Reference fingerprints of every model the benchmark builds (tests/fingerprint.py):
    the code must build exactly these models."""
    return json.loads((TESTS / "reference_fingerprint.json").read_text())
