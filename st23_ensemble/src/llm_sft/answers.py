"""Сырые ответы модели на диске: запись порциями, чтение, продолжение.

Порция part-NNNN.jsonl записывается целиком и больше не меняется. Ответ определяется парой
(id предложения, номер ответа), поэтому при продолжении считаются только недостающие пары.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


def request_seed(gen_seed: int, split: str, sentence_id: str, sample: int) -> int:
    """Свой сид у каждого ответа.

    У авторов в SamplingParams уходил один и тот же seed=seed_run, а менялся только сид движка, поэтому
    «пять сидов инференса» почти повторяли друг друга. Здесь сид запроса зависит от gen_seed, предложения и
    номера ответа: ответы независимы, а недостающие после обрыва получают те же сиды.
    """
    key = f"{gen_seed}|{split}|{sentence_id}|{sample}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") >> 2


def part_paths(folder) -> list[Path]:
    return sorted(Path(folder).glob("part-*.jsonl"))


def read_answers(folder) -> dict[tuple[str, int], dict]:
    answers = {}
    for path in part_paths(folder):
        with open(path, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                answers.setdefault((row["id"], row["sample"]), row)
    return answers


def write_part(folder, rows: list[dict]) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    existing = part_paths(folder)
    number = int(existing[-1].stem.split("-")[1]) + 1 if existing else 0
    path, tmp = folder / f"part-{number:04d}.jsonl", folder / ".part.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.rename(path)
    return path


def pending(ids: list[str], n_samples: int, done) -> list[tuple[str, int]]:
    """Недостающие ответы. Ответы одного предложения идут подряд: vLLM переиспользует кэш промпта."""
    return [(i, k) for i in ids for k in range(n_samples) if (i, k) not in done]


def sync_from_store(folder, store, rel: str, log=print) -> None:
    """Скачать порции, которых нет локально. Загруженная не целиком порция пропускается, её ответы посчитаются снова."""
    for item in store.listdir(rel):
        target = Path(folder) / item["name"]
        if target.match("part-*.jsonl") and not target.exists():
            tmp = target.with_name(f".{target.name}.check")
            store.download_file(f"{rel}/{item['name']}", tmp)
            try:
                with open(tmp, encoding="utf-8") as f:
                    for line in f:
                        row = json.loads(line)
                        row["id"], row["sample"], row["seed"], row["text"]
                tmp.rename(target)
            except (ValueError, KeyError, TypeError):
                tmp.unlink()
                log(f"{rel}/{item['name']} на Диске испорчен, эти ответы будут посчитаны заново")


IDENTITY = "identity.json"  # лежит в папке ответов: каким адаптером и с какими параметрами они получены


def upload_missing(folder, store, rel: str, log=print) -> bool:
    """Загружает порции, которых на Диске нет или которые загрузились не целиком. Сбой Диска генерацию не останавливает.

    identity.json уходит раньше порций: без него в другом сеансе эти ответы можно было бы принять за ответы другого адаптера.
    """
    folder = Path(folder)
    try:
        id_file, id_rel = folder.parent / IDENTITY, f"{rel.rpartition('/')[0]}/{IDENTITY}"
        if id_file.exists() and store.stat(id_rel) is None:
            store.upload_file(id_file, id_rel)
        remote = {i["name"]: i for i in store.listdir(rel)}
        for path in part_paths(folder):
            if not store.has_same_file(remote.get(path.name), path):
                store.upload_file(path, f"{rel}/{path.name}")
        return True
    except Exception as e:
        log(f"ВНИМАНИЕ: ответы не загружены на Диск ({e}). Локально они сохранены в {folder}, генерация идёт дальше. "
            "Последняя ячейка попробует загрузить их ещё раз; в архиве с результатами они тоже будут")
        return False
