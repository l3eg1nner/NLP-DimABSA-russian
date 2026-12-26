"""Raw model answers on disk: chunked writing, reading, resuming.

A chunk part-NNNN.jsonl is written as a whole and never changes afterwards. An answer is identified by the pair
(id sentence, answer number), so only the missing pairs are generated on resume.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


def request_seed(gen_seed: int, split: str, sentence_id: str, sample: int) -> int:
    """A separate seed for every answer.

    In the authors' code SamplingParams received the same seed=seed_run and only the engine seed changed, so the
    five "inference seeds" almost repeated each other. Here the request seed depends on gen_seed, the sentence and
    the answer number: answers are independent, and answers missing after a break get the same seeds.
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
    """Missing answers. Answers to one sentence are consecutive: vLLM reuses the prompt cache."""
    return [(i, k) for i in ids for k in range(n_samples) if (i, k) not in done]


def sync_from_store(folder, store, rel: str, log=print) -> None:
    """Download chunks that are missing locally. A partially uploaded chunk is skipped, its answers are generated again."""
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
                log(f"{rel}/{item['name']} is corrupted on Yandex Disk, these answers will be generated again")


IDENTITY = "identity.json"  # stored in the answers folder: which adapter and parameters produced them


def upload_missing(folder, store, rel: str, log=print) -> bool:
    """Uploads chunks that are missing on Yandex Disk or were uploaded partially. A Yandex Disk failure does not stop generation.

    identity.json is uploaded before the chunks: without it another session could take these answers for answers of another adapter.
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
        log(f"WARNING: answers were not uploaded to Yandex Disk ({e}). They are saved locally in {folder}, generation continues. "
            "The last cell will try to upload them again; they are also included in the results archive")
        return False
