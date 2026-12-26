"""Загрузка официальных данных Track A и перевод записей в кортежи."""
from __future__ import annotations

import json
from pathlib import Path

LIST_KEY = {1: "Aspect_VA", 2: "Triplet", 3: "Quadruplet"}
# Поля ключа в порядке кортежа; за ними всегда идут v и a.
KEY_FIELDS = {2: ("Aspect", "Opinion"), 3: ("Aspect", "Category", "Opinion")}

# Единственный кортеж предложения имеет arousal 16.5; ukr и tat — переводы rus с теми же ID.
TRAIN_OUTLIER_IDS = frozenset({"24713:3_998"})
OUTLIER_LANGS = frozenset({"rus", "ukr", "tat"})


def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, records) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_gold(track_a_dir, subtask: int, lang: str, domain: str, split: str) -> list[dict]:
    """Записи в официальном формате. Из train удаляется предложение-выброс."""
    if subtask not in LIST_KEY:
        raise ValueError(f"subtask должен быть 1, 2 или 3, получено {subtask!r}")
    if split not in ("train", "dev", "test"):
        raise ValueError(f"split должен быть train, dev или test, получено {split!r}")
    suffix = "train_alltasks" if split == "train" else f"{split}_task{subtask}"
    path = Path(track_a_dir) / f"subtask_{subtask}" / lang / f"{lang}_{domain}_{suffix}.jsonl"
    records = read_jsonl(path)
    if split == "train" and lang in OUTLIER_LANGS:
        records = [r for r in records if r["ID"] not in TRAIN_OUTLIER_IDS]
    return records


def parse_va(va: str) -> tuple[float, float]:
    v, a = va.split("#")
    return float(v), float(a)


def gold_to_tuples(record: dict, subtask: int) -> list[tuple]:
    """Кортежи одной записи (gold или предсказание в официальном формате).

    В train для ST2 тройки лежат внутри Quadruplet, поэтому есть запасной ключ.
    """
    if subtask not in KEY_FIELDS:
        raise ValueError(f"Кортежи определены только для подзадач 2 и 3, получено {subtask!r}")
    items = record.get(LIST_KEY[subtask])
    if items is None and subtask == 2:
        items = record.get(LIST_KEY[3])
    if items is None:
        raise KeyError(f"В записи {record.get('ID')!r} нет поля {LIST_KEY[subtask]}")
    return [tuple(q[f] for f in KEY_FIELDS[subtask]) + parse_va(q["VA"]) for q in items]


def records_to_dict(records: list[dict], subtask: int) -> dict[str, list[tuple]]:
    """Весь корпус: ID -> кортежи. Повтор ID считаем ошибкой данных."""
    out = {r["ID"]: gold_to_tuples(r, subtask) for r in records}
    if len(out) != len(records):
        raise ValueError("В записях повторяются ID")
    return out


def review_id(sentence_id: str) -> str:
    """Отзыв, к которому относится предложение: часть ID до двоеточия."""
    return sentence_id.split(":", 1)[0]
