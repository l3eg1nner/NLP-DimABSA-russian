"""Recompute the final ST1 results from the stored predictions, without a GPU.

Usage (from st1_regression/): PYTHONPATH=src python -m dimabsa.final_table
"""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .data import DATA_ROOT, source
from .evaluate import official
from .result_analysis import by_polarity, intervals, load_results, read_json, review_bootstrap

EXPERIMENTS = Path(__file__).resolve().parents[2] / "experiments"
ENSEMBLES = ("ensemble_a", "ensemble_b")
VARIANTS = ("raw", "arousal", "arousal_valence")
SEEDS = tuple(f"seed{seed}" for seed in range(42, 48))
PUBLISHED = {"PAI": 1.2190, "TeleAI": 1.2456}


def run_of(experiment):
    (config,) = (EXPERIMENTS / experiment / "runs").glob("*/config.json")
    return config.parent


def russian_results():
    """Final systems on the Russian test set with 95% intervals (4000 resamples of reviews)."""
    table, predictions, gold, reviews, _ = load_results(run_of("06_arousal_valence_calibration"))
    test = {(system, variant): pred for (split, system, variant), pred in predictions.items()
            if split == "test" and variant in VARIANTS}
    ci = intervals(review_bootstrap(test, gold["test"], reviews["test"]))
    ci = ci[ci["axis"] == "VA"].set_index(["system", "variant"])
    scored = table[table["split"] == "TEST"].set_index(["system", "variant"])
    rows = []
    for variant in VARIANTS:
        for system in (*SEEDS, *ENSEMBLES):
            row, bounds = scored.loc[(system, variant)], ci.loc[(system, variant)]
            np.testing.assert_allclose(row["RMSE_VA"], bounds["rmse"], rtol=0, atol=1e-10)
            rows.append({"system": system, "variant": variant,
                         **{key: row[key] for key in ("RMSE_VA", "RMSE_V", "RMSE_A")},
                         "ci_low": bounds["ci_low"], "ci_high": bounds["ci_high"]})
    polarity = by_polarity({key: pred for key, pred in predictions.items()
                            if key[0] == "test" and key[1] in ENSEMBLES and key[2] in VARIANTS}, gold)
    return pd.DataFrame(rows), polarity


def translated_results():
    """Uncalibrated ensembles on the Ukrainian and Tatar translations of the test set."""
    run, rows = run_of("05_final_ensemble"), []
    with TemporaryDirectory() as work:
        for row in read_json(run / "metrics" / "test.json"):
            if row["model"] not in ENSEMBLES or row["corpus"] == "rus_restaurant":
                continue
            result = official(DATA_ROOT, run / row["artifact"], source(DATA_ROOT, row["corpus"], "test"),
                              Path(work) / "evaluator.log")
            np.testing.assert_allclose(result["RMSE_VA"], row["RMSE_VA"], rtol=0, atol=1e-10)
            rows.append({"corpus": row["corpus"], "system": row["model"], "RMSE_VA": result["RMSE_VA"],
                         "PAI": row["pai_test_reference"], "TeleAI": row["teleai_test_reference"]})
    return pd.DataFrame(rows)


def main():
    russian, polarity = russian_results()
    translated = translated_results()
    russian.to_csv(EXPERIMENTS / "final_results.csv", index=False, float_format="%.6f")
    print("Russian test set, RMSE_VA (lower is better), 95% interval over reviews\n")
    print(russian.to_string(index=False, float_format="%.4f"))
    print("\nMeans")
    for variant in VARIANTS:
        part = russian[russian["variant"] == variant].set_index("system")["RMSE_VA"]
        print(f"{variant:16} single models {part.loc[list(SEEDS)].mean():.4f} "
              f"(SD {part.loc[list(SEEDS)].std():.4f}), ensembles {part.loc[list(ENSEMBLES)].mean():.4f}")
    print("Published:", ", ".join(f"{team} {value:.4f}" for team, value in PUBLISHED.items()))
    print("\nBy gold valence\n")
    print(polarity[["system", "variant", "gold_valence", "n", "RMSE_VA"]]
          .to_string(index=False, float_format="%.4f"))
    print("\nUkrainian and Tatar, uncalibrated\n")
    print(translated.to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
