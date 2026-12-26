import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="session")
def official():
    """Пути к официальному репозиторию; без него тесты на данных пропускаются."""
    base = ROOT / "external" / "DimABSA2026"
    if not base.is_dir():
        pytest.skip("Нет external/DimABSA2026, см. research/directions/00_common.md")
    return {"track_a": base / "task-dataset" / "track_a",
            "script": base / "evaluation_script" / "metrics_subtask_1_2_3.py"}
