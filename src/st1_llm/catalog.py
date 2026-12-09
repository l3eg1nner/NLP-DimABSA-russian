"""Registered direction 01 experiments and their checked-in plans."""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
STAGES = {
    1: "01_teleai_baseline", 2: "02_arousal_calibration", 3: "03_backbone_comparison",
    4: "04_data_composition", 5: "05_final_ensemble", 6: "06_regression_vs_generation",
}


def definition(stage):
    path = REPO / "experiments" / "st1_llm" / STAGES[stage] / "config.json"
    return json.loads(path.read_text(encoding="utf-8"))
