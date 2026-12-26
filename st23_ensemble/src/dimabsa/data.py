"""Loading of the official Track A data and conversion of records to tuples."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

LIST_KEY = {1: "Aspect_VA", 2: "Triplet", 3: "Quadruplet"}
# Key fields in tuple order; they are always followed by v and a.
KEY_FIELDS = {2: ("Aspect", "Opinion"), 3: ("Aspect", "Category", "Opinion")}

# The only tuple of this sentence has arousal 16.5; ukr and tat are translations of rus with the same ID.
TRAIN_OUTLIER_IDS = frozenset({"24713:3_998"})
OUTLIER_LANGS = frozenset({"rus", "ukr", "tat"})


def read_jsonl(path) -> list[dict]:
    """Records of a JSON Lines file; a missing file is looked up with the .gz suffix."""
    path = Path(path)
    if not path.exists() and Path(f"{path}.gz").is_file():
        path = Path(f"{path}.gz")
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, records) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_gold(track_a_dir, subtask: int, lang: str, domain: str, split: str) -> list[dict]:
    """Records in the official format. The outlier sentence is removed from train."""
    if subtask not in LIST_KEY:
        raise ValueError(f"subtask must be 1, 2 or 3, got {subtask!r}")
    if split not in ("train", "dev", "test"):
        raise ValueError(f"split must be train, dev or test, got {split!r}")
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
    """Tuples of one record (gold or a prediction in the official format).

    In the ST2 train files the triplets are stored under Quadruplet, hence the fallback key.
    """
    if subtask not in KEY_FIELDS:
        raise ValueError(f"Tuples are defined only for subtasks 2 and 3, got {subtask!r}")
    items = record.get(LIST_KEY[subtask])
    if items is None and subtask == 2:
        items = record.get(LIST_KEY[3])
    if items is None:
        raise KeyError(f"Record {record.get('ID')!r} has no field {LIST_KEY[subtask]}")
    return [tuple(q[f] for f in KEY_FIELDS[subtask]) + parse_va(q["VA"]) for q in items]


def records_to_dict(records: list[dict], subtask: int) -> dict[str, list[tuple]]:
    """Whole corpus: ID -> tuples. A repeated ID is a data error."""
    out = {r["ID"]: gold_to_tuples(r, subtask) for r in records}
    if len(out) != len(records):
        raise ValueError("Records contain repeated IDs")
    return out


def review_id(sentence_id: str) -> str:
    """Review a sentence belongs to: the part of the ID before the colon."""
    return sentence_id.split(":", 1)[0]
