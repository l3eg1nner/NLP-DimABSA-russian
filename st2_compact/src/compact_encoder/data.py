"""Track A, subtask 2. All spans are character offsets in the source text, right end exclusive."""
import json
import re
from dataclasses import dataclass
from itertools import product
from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

SEED = 143
ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs"
EXTERNAL = ROOT / "external/DimABSA2026"
DATA = EXTERNAL / "task-dataset/track_a/subtask_2"
LANGS = ("rus", "ukr", "tat")
OUTLIER = "24713:3_998"
# The normalised text of these translations coincides with an official dev or test sentence.
EXCLUDED = {("ukr", "17398:0_697"), ("tat", "20417:24_872")}


@dataclass
class Example:
    id: str
    text: str
    pairs: list[tuple[str, str, float, float]]

    @property
    def review(self):
        return self.id.split(":")[0]

    def spans(self):
        return [(*locate(self.text, a, o), v, r) for a, o, v, r in self.pairs]


def locate(text, aspect, opinion):
    """Finds the closest pair of aspect and opinion mentions in the text."""

    def occurrences(s):
        spans = [m.span() for m in re.finditer(re.escape(s), text, flags=re.IGNORECASE)]
        # For example, "зал" (hall) also occurs inside the word "оказался" (turned out).
        words = [(l, r) for l, r in spans if (not l or not text[l-1].isalnum())
                 and (r == len(text) or not text[r].isalnum())]
        return words or spans

    def distance(pair):
        (i, j), (k, l) = pair
        return abs(i + j - k - l)

    options = product(occurrences(aspect), occurrences(opinion))
    pair = min(options, key=distance, default=None)
    if pair is None:
        raise ValueError(f"Pair {aspect!r}, {opinion!r} not found in the text: {text!r}")
    return pair


def read(path, train=False):
    rows = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            row = json.loads(line)
            labels = row["Quadruplet" if train else "Triplet"]
            if train and row["ID"] == OUTLIER:
                continue
            # Otherwise some of the real aspects would be labelled O.
            if train and any(x[k] == "NULL" for x in labels for k in ("Aspect", "Opinion")):
                continue

            pairs = []
            for x in labels:
                v, r = map(float, x["VA"].split("#"))
                if not (1 <= v <= 9 and 1 <= r <= 9):
                    raise ValueError(f"Invalid VA, {row['ID']}: {x}")
                pairs.append((x["Aspect"], x["Opinion"], v, r))

            text = row["Text"] if train else row.get("Text", "")  # A submission file has no Text field
            rows.append(Example(row["ID"], text, pairs))

    if not rows or len({x.id for x in rows}) != len(rows):
        raise ValueError(f"Empty file or duplicate IDs: {path}")
    return rows


def load(lang="rus", split="train"):
    suffix = "train_alltasks" if split == "train" else f"{split}_task2"
    return read(DATA / lang / f"{lang}_restaurant_{suffix}.jsonl", split == "train")


def normalize(text):
    """Normalises the text; used only to find duplicates."""
    return " ".join(re.findall(r"\w+", text.lower().replace("\u0451", "е")))


def english():
    # These are independent reviews, their IDs are unrelated to the Russian ones. Repeated texts are kept once.
    rows = {}
    for x in load("eng"):
        rows.setdefault(normalize(x.text), x)
    return list(rows.values())


def groups(rows):
    """Puts reviews that share a sentence into one group."""
    group = {x.review: x.review for x in rows}
    seen = {}
    for x in rows:
        other = seen.setdefault(normalize(x.text), x.review)
        a, b = group[x.review], group[other]
        if a != b:
            group = {key: a if val == b else val for key, val in group.items()}
    return [group[x.review] for x in rows]


def folds(rows):
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    strata = [min(4, len(x.pairs)) for x in rows]
    return {rows[i].id: f for f, (_, valid) in enumerate(cv.split(rows, strata, groups(rows)))
            for i in valid}


def inner_split(rows):
    splitter = GroupShuffleSplit(n_splits=1, test_size=.15, random_state=SEED)
    fit, stop = next(splitter.split(rows, groups=groups(rows)))
    return [rows[i] for i in fit], [rows[i] for i in stop]
