"""Registered direction 01 experiments and their checked-in plans."""
from dataclasses import dataclass
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
STAGES = {
    1: "01_teleai_baseline", 2: "02_arousal_calibration", 3: "03_backbone_comparison",
    4: "04_data_composition", 5: "05_final_ensemble", 6: "06_regression_vs_generation",
    7: "07_arousal_valence_calibration",
}
CPU_STAGES = {2, 7}  # Post-processing of stored predictions. No training and no GPU.


def definition(stage):
    path = REPO / "experiments" / STAGES[stage] / "config.json"
    return json.loads(path.read_text(encoding="utf-8"))


DEFAULTS = {'models': ['Qwen/Qwen2.5-7B', 'Qwen/Qwen3-8B'],
 'model_revisions': {},
 'corpora': ['eng_laptop',
             'eng_restaurant',
             'jpn_finance',
             'jpn_hotel',
             'rus_restaurant',
             'ukr_restaurant',
             'tat_restaurant',
             'zho_finance',
             'zho_laptop',
             'zho_restaurant'],
 'epochs': 10,
 'seeds': [42],
 'folds': [0, 1, 2, 3, 4],
 'profile': 'a100',
 'device': 'cuda',
 'effective_batch': 32,
 'max_length': 128,
 'checkpointing': True,
 'checkpoint_interval_seconds': 1200,
 'aggregate': 'mean',
 'reference': False,
 'phase2': False,
 'rdrop': False,
 'pgd': False,
 'resume': True,
 'mode': 'full'}

PROFILES = {'a100': {'microbatch': 4, 'eval_batch': 16},
 'l4': {'microbatch': 2, 'eval_batch': 8},
 'cpu': {'microbatch': 2, 'eval_batch': 4, 'device': 'cpu'},
 't4': {'microbatch': 1, 'eval_batch': 4}}

@dataclass
class RunConfig:
    stage: int
    run_name: str
    work_dir: Path
    yadisk_dir: str
    options: dict
    dependencies: dict

    @property
    def experiment(self):
        return STAGES[self.stage]

    @property
    def remote_root(self):
        return f"{self.yadisk_dir}/{self.experiment}/{self.run_name}"

    @property
    def run_dir(self):
        return self.work_dir / self.experiment / self.run_name

    @property
    def dataset(self):
        return self.work_dir / "external" / "DimABSA2026"

    @property
    def args(self):
        self.run_dir.mkdir(parents=True, exist_ok=True)
        options = self.run_dir / "colab_options.json"
        dependencies = self.run_dir / "dependencies.json"
        options.write_text(json.dumps(self.options), encoding="utf-8")
        dependencies.write_text(json.dumps(self.dependencies), encoding="utf-8")
        return ("--stage", self.stage, "--run-id", self.run_name, "--options", options,
                "--dependencies", dependencies, "--data", self.dataset, "--output", self.work_dir,
                "--yadisk-dir", self.yadisk_dir)
