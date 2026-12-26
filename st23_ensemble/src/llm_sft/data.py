"""Which sentences are used for training and which for evaluation."""
from __future__ import annotations

from dimabsa.data import load_gold

from .config import DATA_MODES, RunConfig


def train_records(cfg: RunConfig) -> list[dict]:
    """Only train, or train+dev. The outlier 24713:3_998 is removed by load_gold (the authors kept it)."""
    records = []
    for split in DATA_MODES[cfg.data_mode]:
        assert split != "test"
        records += load_gold(cfg.track_a_dir, cfg.subtask, cfg.lang, cfg.domain, split)
    ids = {r["ID"] for r in records}
    if len(ids) != len(records):
        raise RuntimeError("Training data contain repeated IDs")
    for split in cfg.eval_splits:
        held_out = load_gold(cfg.track_a_dir, cfg.subtask, cfg.lang, cfg.domain, split)
        if ids & {r["ID"] for r in held_out} or {r["Text"] for r in records} & {r["Text"] for r in held_out}:
            raise RuntimeError(f"Sentences from {split} are in the training data")
    if cfg.smoke_test and not cfg.smoke_longest:  # with smoke_longest the examples are selected by longest_examples by token count
        records = records[: cfg.smoke_train_examples]
    return records


def longest_examples(examples: list, n: int) -> list:
    """n longest examples by token count in the original order: a smoke test of peak memory in the worst case."""
    chosen = set(sorted(range(len(examples)), key=lambda i: (-len(examples[i].input_ids), i))[:n])
    return [e for i, e in enumerate(examples) if i in chosen]


def eval_records(cfg: RunConfig, split: str) -> list[dict]:
    if split not in cfg.eval_splits:
        raise ValueError(f"{split} is not listed in eval_splits")
    records = load_gold(cfg.track_a_dir, cfg.subtask, cfg.lang, cfg.domain, split)
    return records[: cfg.smoke_eval_examples] if cfg.smoke_test else records


def val_records(cfg: RunConfig) -> list[dict]:
    """Dev for monitoring the loss during training. Empty if dev itself is used for training."""
    if "dev" in DATA_MODES[cfg.data_mode]:
        return []
    records = load_gold(cfg.track_a_dir, cfg.subtask, cfg.lang, cfg.domain, "dev")
    return records[: cfg.smoke_eval_examples] if cfg.smoke_test else records
