"""Какие предложения идут в обучение и какие в оценку."""
from __future__ import annotations

from dimabsa.data import load_gold

from .config import DATA_MODES, RunConfig


def train_records(cfg: RunConfig) -> list[dict]:
    """Только train или train+dev. Выброс 24713:3_998 удаляет load_gold (у авторов он оставался)."""
    records = []
    for split in DATA_MODES[cfg.data_mode]:
        assert split != "test"
        records += load_gold(cfg.track_a_dir, cfg.subtask, cfg.lang, cfg.domain, split)
    ids = {r["ID"] for r in records}
    if len(ids) != len(records):
        raise RuntimeError("В обучающих данных повторяются ID")
    for split in cfg.eval_splits:
        held_out = load_gold(cfg.track_a_dir, cfg.subtask, cfg.lang, cfg.domain, split)
        if ids & {r["ID"] for r in held_out} or {r["Text"] for r in records} & {r["Text"] for r in held_out}:
            raise RuntimeError(f"Предложения из {split} попали в обучение")
    if cfg.smoke_test and not cfg.smoke_longest:  # при smoke_longest примеры отбирает longest_examples по токенам
        records = records[: cfg.smoke_train_examples]
    return records


def longest_examples(examples: list, n: int) -> list:
    """n самых длинных по токенам примеров в исходном порядке: быстрая проверка пика памяти на худшем случае."""
    chosen = set(sorted(range(len(examples)), key=lambda i: (-len(examples[i].input_ids), i))[:n])
    return [e for i, e in enumerate(examples) if i in chosen]


def eval_records(cfg: RunConfig, split: str) -> list[dict]:
    if split not in cfg.eval_splits:
        raise ValueError(f"{split} не указан в eval_splits")
    records = load_gold(cfg.track_a_dir, cfg.subtask, cfg.lang, cfg.domain, split)
    return records[: cfg.smoke_eval_examples] if cfg.smoke_test else records


def val_records(cfg: RunConfig) -> list[dict]:
    """Dev для наблюдения за потерями во время обучения. Пусто, если dev сам участвует в обучении."""
    if "dev" in DATA_MODES[cfg.data_mode]:
        return []
    records = load_gold(cfg.track_a_dir, cfg.subtask, cfg.lang, cfg.domain, "dev")
    return records[: cfg.smoke_eval_examples] if cfg.smoke_test else records
