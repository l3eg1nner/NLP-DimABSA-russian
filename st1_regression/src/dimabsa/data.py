"""DimABSA Track A data, with labels kept separate from model inputs."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

DATA_REVISION = "bdc93be1224106ae7d3eb95739c02a76ed4ae8a1"
DATA_ROOT = Path(__file__).resolve().parents[3] / "external" / "DimABSA2026"
TRANSLATIONS = ("rus_restaurant", "ukr_restaurant", "tat_restaurant")
CORPORA = (
    "eng_laptop", "eng_restaurant", "jpn_finance", "jpn_hotel",
    *TRANSLATIONS, "zho_finance", "zho_laptop", "zho_restaurant",
)
OUTLIER = "24713:3_998"


@dataclass(frozen=True)
class Example:
    corpus: str
    id: str
    aspect: str
    text: str

    @property
    def key(self):
        return self.corpus, self.id, self.aspect.lower()

    @property
    def group(self):
        namespace = "translated" if self.corpus in TRANSLATIONS else self.corpus
        return namespace, self.id.split(":", 1)[0]


@dataclass
class Dataset:
    inputs: list[Example]
    labels: np.ndarray

    def select(self, mask):
        return Dataset([x for x, keep in zip(self.inputs, mask, strict=True) if keep],
                       self.labels[np.asarray(mask, dtype=bool)])


def jsonl(path):
    with Path(path).open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def source(root, corpus, split):
    if corpus not in CORPORA:
        raise ValueError(f"Unknown corpus {corpus}")
    task = 2 if split == "dev2" else 1
    folder = Path(root) / "task-dataset" / "track_a" / f"subtask_{task}" / corpus.split("_")[0]
    suffixes = {"train": ("train_alltasks", "train_task1"), "dev": ("dev_task1",),
                "dev2": ("dev_task2",), "test": ("test_task1",)}
    files = [folder / f"{corpus}_{suffix}.jsonl" for suffix in suffixes[split]]
    for path in files:
        if path.is_file():
            return path
    raise FileNotFoundError(files)


def records(root, corpus, split):
    for row in jsonl(source(root, corpus, split)):
        if split == "train" and corpus in TRANSLATIONS and row["ID"] == OUTLIER:
            continue
        key = next(key for key in ("Aspect_VA", "Triplet", "Quadruplet") if key in row)
        yield row, row[key]


def load(root, corpora, split, aggregate="mean", labels=True):
    examples, targets = {}, defaultdict(list)
    for corpus in corpora:
        for row, aspects in records(root, corpus, split):
            for item in aspects:
                x = Example(corpus, row["ID"], item["Aspect"], row["Text"])
                if x.key in examples and examples[x.key].text != x.text:
                    raise ValueError(f"Conflicting texts for {x.key}")
                examples.setdefault(x.key, x)
                if labels:
                    va = tuple(map(float, item["VA"].split("#")))
                    if len(va) != 2 or not all(1 <= v <= 9 for v in va):
                        raise ValueError(f"Invalid VA in {split}, {x.key}")
                    targets[x.key].append(va)
    if not examples:
        raise ValueError(f"Empty {split} split")
    if not labels:
        return list(examples.values())
    if aggregate not in {"mean", "first"}:
        raise ValueError(aggregate)
    values = [np.mean(targets[key], axis=0) if aggregate == "mean" else targets[key][0]
              for key in examples]
    return Dataset(list(examples.values()), np.asarray(values, dtype=float))


def fold_manifest(root):
    by_corpus = {}
    for corpus in TRANSLATIONS:
        by_corpus[corpus] = {row["ID"]: len(items) for row, items in records(root, corpus, "train")}
    rus = by_corpus[TRANSLATIONS[0]]
    if any(by_corpus[corpus] != rus for corpus in TRANSLATIONS[1:]):
        raise ValueError("Translated train IDs or number of annotations differ")
    ids = list(rus)
    groups = [i.split(":", 1)[0] for i in ids]
    strata = [min(4, rus[i]) for i in ids]
    folds = {}
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=2026)
    for fold, (train, val) in enumerate(splitter.split(ids, strata, groups)):
        assert not {groups[i] for i in train} & {groups[i] for i in val}
        folds.update({ids[i]: fold for i in val})
    assert len(folds) == len(ids)
    return folds


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def split_train(data, seed, folds, fold, validation_fraction=.1):
    outer = data.select([x.corpus in TRANSLATIONS and folds[x.id] == fold
                         for x in data.inputs])
    pool = data.select([x.corpus not in TRANSLATIONS or folds[x.id] != fold
                        for x in data.inputs])
    by_namespace = defaultdict(set)
    for x in pool.inputs:
        by_namespace[x.group[0]].add(x.group)
    held = set()
    for namespace_groups in by_namespace.values():
        groups = sorted(namespace_groups)
        if len(groups) < 2:
            continue
        _, indices = next(GroupShuffleSplit(n_splits=1, test_size=validation_fraction,
                                             random_state=seed).split(groups, groups=range(len(groups))))
        held.update(groups[i] for i in indices)
    train = pool.select([x.group not in held for x in pool.inputs])
    validation = pool.select([x.group in held for x in pool.inputs])
    if not train.inputs or not validation.inputs:
        raise ValueError("Insufficient independent TRAIN groups for validation")
    return train, validation, outer


def audit(root):
    """Report official overlaps using metadata, without parsing held-out VA."""
    ids, groups, texts = {}, {}, {}
    counts = {}
    for split in ("train", "dev", "test"):
        examples = load(root, CORPORA, split, labels=False)
        ids[split] = {(x.group[0], x.id) for x in examples}
        groups[split] = {x.group for x in examples}
        texts[split] = {(x.corpus, x.text.strip().casefold()) for x in examples}
        counts[split] = dict(Counter(x.corpus for x in examples))
    overlap = {f"{a}/{b}": {"ids": len(ids[a] & ids[b]), "reviews": len(groups[a] & groups[b]),
                           "texts": len(texts[a] & texts[b])}
               for a, b in (("train", "dev"), ("train", "test"), ("dev", "test"))}
    return {"pairs": counts, "overlap": overlap}


def exclude_heldout_train(root, data):
    heldout = [x for split in ("dev", "test", "dev2")
               for x in load(root, TRANSLATIONS if split == "dev2" else CORPORA,
                             split, labels=False)]
    groups = {x.group for x in heldout}
    texts = {(x.corpus, x.text.strip().casefold()) for x in heldout}
    return data.select([x.group not in groups and (x.corpus, x.text.strip().casefold()) not in texts
                        for x in data.inputs])
