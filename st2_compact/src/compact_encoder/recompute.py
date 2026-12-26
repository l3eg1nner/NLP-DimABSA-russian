"""Recomputes the test results of the final model from saved predictions with the official scorer."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .data import LANGS, SEED, load, read
from .metrics import bootstrap, counts, official

SEEDS = (SEED, 152, 167)
MODES = ("raw", "dev", "dev_va")
PREDICTIONS = Path(__file__).resolve().parents[2] / "experiments/08_final_test/predictions"


def prediction_file(folder, lang, seed, mode):
    """If the valence shift is zero, dev_va equals dev and only dev is stored."""
    path = folder / f"{lang}_{seed}_{mode}.jsonl"
    if mode == "dev_va" and not path.exists():
        path = folder / f"{lang}_{seed}_dev.jsonl"
    return path


def recompute(precision):
    """Returns cF1 per language, seed and mode, and the bootstrap samples of the Russian mean."""
    results, samples = [], []
    with TemporaryDirectory() as tmp:
        for lang in LANGS:
            rows = load(lang, "test")
            for seed in SEEDS:
                for mode in MODES:
                    saved = read(prediction_file(PREDICTIONS / precision, lang, seed, mode))
                    if [x.id for x in saved] != [x.id for x in rows]:
                        raise ValueError(f"IDs differ from the test set: {precision}, {lang}, {seed}, {mode}")
                    answers = [x.pairs for x in saved]
                    # official() also checks that the scorer agrees with our implementation.
                    official(lang, rows, answers, Path(tmp) / "predictions.jsonl")
                    reviews = counts(rows, answers)
                    gold, n, _, tp = reviews.sum(axis=0)
                    results.append({"lang": lang, "seed": seed, "mode": mode, "cf1": 2 * tp / (gold + n)})
                    if (lang, mode) == ("rus", "dev_va"):
                        gold, n, _, tp = reviews[bootstrap(len(reviews))].sum(axis=1).T
                        samples.append(2 * tp / (gold + n))
    return pd.DataFrame(results), np.mean(samples, axis=0)


if __name__ == "__main__":
    for precision in ("fp32", "int4_16"):
        table, samples = recompute(precision)
        result = table.pivot(index=["lang", "mode"], columns="seed", values="cf1")
        summary = table.groupby(["lang", "mode"]).cf1.agg(["mean", "std"])
        print(f"\n{precision}\n{result.join(summary).round(4)}")
        print("rus dev_va, 95% CI over reviews:", np.quantile(samples, [.025, .975]).round(4))
