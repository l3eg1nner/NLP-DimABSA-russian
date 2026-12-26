import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="session")
def official():
    """Paths of the official repository; without it the tests on real data are skipped."""
    base = ROOT.parent / "external" / "DimABSA2026"
    if not base.is_dir():
        pytest.skip("external/DimABSA2026 not found, see README.md")
    return {"track_a": base / "task-dataset" / "track_a",
            "script": base / "evaluation_script" / "metrics_subtask_1_2_3.py"}
