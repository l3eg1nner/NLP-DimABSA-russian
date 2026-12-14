"""CPU analysis of archived Russian ST1 submissions and training records."""
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import DATA_REVISION, jsonl, source
from .evaluate import official, scores

CORPUS = "rus_restaurant"
METRICS = ["RMSE_VA", "RMSE_V", "RMSE_A", "PCC_V", "PCC_A", "bias_V", "bias_A"]
DIMENSIONS = ["V", "A"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def va_rows(path):
    seen_ids = set()
    for row in jsonl(path):
        identifier = row["ID"]
        if not isinstance(identifier, str) or identifier in seen_ids:
            raise ValueError(f"{path}: invalid or duplicate ID {identifier!r}")
        seen_ids.add(identifier)
        for item in row["Aspect_VA"]:
            # The pinned evaluator interprets each component as a numeric literal.
            if not re.fullmatch(r"[1-9](?:\.[0-9]+)?#[1-9](?:\.[0-9]+)?", item["VA"]):
                raise ValueError(f"{path}: invalid VA for {identifier}")
            va = tuple(map(float, item["VA"].split("#")))
            if max(va) > 9:
                raise ValueError(f"{path}: VA outside [1, 9] for {identifier}")
            yield (identifier, item["Aspect"].lower()), va


def pairs(prediction_file, gold_rows):
    pred_rows = list(va_rows(prediction_file))
    predictions = dict(pred_rows)
    gold_keys = {key for key, _ in gold_rows}
    if len(predictions) != len(pred_rows):
        raise ValueError(f"{prediction_file}: repeated ID/Aspect in predictions")
    missing, extra = gold_keys - predictions.keys(), predictions.keys() - gold_keys
    if missing or extra:
        raise ValueError(f"{prediction_file}: missing {sorted(missing)[:5]}, extra {sorted(extra)[:5]}")
    return np.array([predictions[key] for key, _ in gold_rows])


def check_data(revision, root):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()

    if not (root / ".git").exists():
        raise FileNotFoundError(f"See research/st1_llm/RESULTS.md for the pinned checkout at {root}")
    remote = git("remote", "get-url", "origin").lower().removesuffix(".git")
    if (revision != DATA_REVISION or git("rev-parse", "HEAD") != revision
            or remote != "https://github.com/dimabsa/dimabsa2026" or git("status", "--porcelain")):
        raise ValueError(f"Expected clean official DimABSA checkout {revision} in {root}")


def load_results(run, data_root):
    config = read_json(run / "config.json")
    check_data(config["dataset_revision"], data_root)
    recorded = pd.read_csv(run / "results.csv").set_index(["split", "corpus", "model", "variant"],
                                                         verify_integrity=True)
    metadata, forecasts, gold, reviews, coverage = [], {}, {}, {}, []
    precision = []
    with TemporaryDirectory() as work:
        for split in ("dev", "test"):
            gold_file = source(data_root, CORPUS, split)
            gold_rows = list(va_rows(gold_file))
            gold[split] = np.array([va for _, va in gold_rows])
            reviews[split] = np.array([key[0].split(":", 1)[0] for key, _ in gold_rows])
            coverage.append({"split": split.upper(), "gold_observations": len(gold_rows),
                             "unique_id_aspect": len({key for key, _ in gold_rows}),
                             "reviews": len(set(reviews[split]))})
            for row in read_json(run / "metrics" / f"{split}.json"):
                if row["corpus"] != CORPUS:
                    continue
                model, variant = row["model"], row["variant"]
                if row["split"] != split or (split, model, variant) in forecasts:
                    raise ValueError(f"Inconsistent metric row: {split}/{model}/{variant}")
                file = run / row["artifact"]
                predicted = pairs(file, gold_rows)
                log = Path(work) / "evaluator.log"
                result = official(data_root, file, gold_file, log)
                stdout = log.read_text(encoding="utf-8")
                for metric in ("PCC_V", "PCC_A"):
                    match = re.search(rf"'{metric}': (?:np\.float64\()?([0-9.eE+-]+)", stdout)
                    if match is None:
                        raise ValueError(f"{file}: official {metric} not found")
                    np.testing.assert_allclose(float(match[1]), result[metric], rtol=0, atol=1e-10)
                flat = recorded.loc[(split, CORPUS, model, variant)]
                for field in [*METRICS, "n"]:
                    np.testing.assert_allclose(result[field], row[field], rtol=0, atol=1e-10,
                                               err_msg=f"{file}: metrics.json/{field}")
                    np.testing.assert_allclose(result[field], flat[field], rtol=0, atol=1e-10,
                                               err_msg=f"{file}: results.csv/{field}")
                forecasts[split, model, variant] = predicted
                metadata.append({"split": split.upper(), "system": model, "variant": variant,
                                 **{field: result[field] for field in [*METRICS, "n"]}})
                precision.append({"split": split.upper(), "system": model, "variant": variant,
                                  "official_RMSE_VA": result["RMSE_VA"],
                                  "archived_full_RMSE_VA": row["full_precision"]["RMSE_VA"],
                                  "official_n": result["n"], "archived_full_n": row["full_precision"]["n"]})
    if len(metadata) != len(recorded.xs(CORPUS, level="corpus")):
        raise ValueError("Russian metrics.json and results.csv rows differ")
    return pd.DataFrame(metadata), forecasts, gold, reviews, pd.DataFrame(precision), pd.DataFrame(coverage)


def training(run):
    rows = []
    for path in sorted(run.glob("runs/*/history.json")):
        cfg = read_json(path.with_name("config.json"))
        best = read_json(path.with_name("best_metrics.json"))
        for epoch in read_json(path):
            rows.append({"system": path.parent.name, "model": cfg["model"], "seed": cfg["seed"],
                         "best_epoch": best["epoch"], **epoch})
    return pd.DataFrame(rows)


def diagnostics(pred, gold, system, stage):
    labels = {"raw": "Без коррекции", "selected": "Выбранная политика"}
    fig, grid = plt.subplots(4, 3, figsize=(11, 12), layout="constrained")
    fig.suptitle(f"{stage} · {system} · русский ST1")
    for s, split in enumerate(("dev", "test")):
        for i, dimension in enumerate(("Valence", "Arousal")):
            dist, scatter, errors = grid[s * 2 + i]
            observed = gold[split][:, i]
            dist.hist(observed, bins=np.linspace(1, 9, 17), density=True, histtype="step",
                      color="black", label="Gold")
            scatter.plot([1, 9], [1, 9], ":", color="0.5")
            errors.axvline(0, color="0.5", linestyle=":")
            for variant, color in zip(labels, ["#3165a0", "#ac5723"], strict=True):
                values = pred[split, system, variant][:, i]
                dist.hist(values, bins=np.linspace(1, 9, 17), density=True, histtype="step",
                          color=color, label=labels[variant])
                scatter.scatter(observed, values, s=6, alpha=.3, color=color)
                errors.hist(values - observed, bins=np.linspace(-8, 8, 65), density=True,
                            histtype="step", color=color, label=f"bias {np.mean(values - observed):+.2f}")
            dist.set(ylabel=f"{split.upper()} · {dimension}", xlim=(1, 9), xlabel="Оценка")
            scatter.set(xlim=(1, 9), ylim=(1, 9), xlabel="Gold", ylabel="Прогноз")
            errors.set(xlabel="Прогноз − gold")
            errors.legend(fontsize=8, loc="upper left")
    for ax, label in zip(grid[0], ["Плотность оценок", "Прогноз и разметка", "Плотность ошибки"], strict=True):
        ax.set_title(label)
    grid[0, 0].legend(fontsize=8, loc="upper left")
    return fig


def history_plot(history):
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for (system, model), rows in history.groupby(["system", "model"]):
        label = system if "-fold" not in system else f"{model.split('/')[-1]} · {system}"
        axs[0].plot(rows["epoch"], rows["loss"], label=label, alpha=.75)
        if "RMSE_VA" in rows and rows["RMSE_VA"].notna().any():
            axs[1].plot(rows["epoch"], rows["RMSE_VA"], alpha=.75)
    axs[0].set(xlabel="Эпоха", ylabel="Потери TRAIN")
    if not axs[1].lines:
        axs[1].remove()
    else:
        axs[1].set(xlabel="Эпоха", ylabel="RMSE VA внутренней валидации TRAIN")
    if history["system"].nunique() <= 7:
        axs[0].legend(fontsize=8)
    return fig


def cv_plot(cv):
    fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
    for candidate, rows in cv.groupby("candidate"):
        means = rows.groupby("fold")["score"].mean()
        ax.plot(means.index, means, marker="o", label=candidate)
    ax.set(xlabel="Внешний фолд TRAIN", ylabel="RMSE VA", xticks=sorted(cv["fold"].unique()))
    ax.legend()
    return fig


def review_bootstrap(predictions, gold, reviews, samples=4000):
    """Reuse the same review draws for every submitted system and score axis."""
    groups, review_index = np.unique(reviews, return_inverse=True)
    counts = np.bincount(review_index)
    rng = np.random.default_rng(2026)
    draws = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=samples)
    sample_sizes = draws @ counts
    estimates = {}
    for key, predicted in predictions.items():
        errors = (predicted - gold) ** 2
        grouped = np.zeros((len(groups), 2))
        np.add.at(grouped, review_index, errors)
        bootstrap_mse = (draws @ grouped) / sample_sizes[:, None]
        estimates[key] = (rmse_axes(errors.mean(axis=0)), rmse_axes(bootstrap_mse))
    return estimates


def rmse_axes(mse):
    return np.sqrt(np.column_stack([np.atleast_2d(mse), np.atleast_2d(mse).sum(axis=1)]))


def contrasts(metrics, comparisons):
    rows = []
    for label, challenger, baselines in comparisons:
        value, samples = metrics[challenger]
        delta = value - np.mean([metrics[key][0] for key in baselines], axis=0)
        replicate = samples - np.mean([metrics[key][1] for key in baselines], axis=0)
        low, high = np.quantile(replicate, [.025, .975], axis=0)
        for i, axis in enumerate(["V", "A", "VA"]):
            rows.append({"contrast": label, "axis": axis, "delta_rmse": delta[0, i],
                         "ci_low": low[i], "ci_high": high[i]})
    return pd.DataFrame(rows)


def ensemble_analysis(run, table, pred, gold):
    seeds = [f"seed{i}" for i in range(42, 48)]
    groups = read_json(run / "selection.json")["groups"]
    spread = (table.query("system in @seeds and variant == 'raw'")
              .groupby("split")[["RMSE_V", "RMSE_A", "RMSE_VA"]].agg(["mean", "std", "min", "max"]))
    spread.columns = ["_".join(field) for field in spread.columns]
    fig, axs = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    correlations = []
    for i, ax in enumerate(axs):
        errors = np.array([pred["test", seed, "raw"][:, i] - gold["test"][:, i] for seed in seeds])
        matrix = pd.DataFrame(np.corrcoef(errors), columns=seeds)
        matrix.insert(0, "system", seeds)
        matrix.insert(0, "axis", DIMENSIONS[i])
        correlations.append(matrix)
        heat = ax.imshow(matrix[seeds], vmin=0, vmax=1, cmap="Blues")
        for y, row in enumerate(matrix[seeds].to_numpy()):
            for x, value in enumerate(row):
                ax.text(x, y, f"{value:.2f}", ha="center", va="center",
                        color="white" if value > .65 else "black")
        ax.set(xticks=range(6), yticks=range(6), xticklabels=[s[4:] for s in seeds],
               yticklabels=[s[4:] for s in seeds], title=f"TEST · ошибки {DIMENSIONS[i]}")
    fig.colorbar(heat, ax=axs, shrink=.77)
    comparisons = []
    for ensemble, members in groups.items():
        comparisons.append((f"{ensemble} raw − mean member RMSE", (ensemble, "raw"),
                            [(member["id"], "raw") for member in members]))
    for ensemble in groups:
        comparisons.append((f"{ensemble} selected − raw", (ensemble, "selected"), [(ensemble, "raw")]))
    for variant in ("raw", "selected"):
        comparisons.append((f"ensemble_b − ensemble_a ({variant})", ("ensemble_b", variant),
                            [("ensemble_a", variant)]))
    return spread.reset_index(), pd.concat(correlations, ignore_index=True), fig, comparisons


def va_transfer(run, table, pred, gold):
    comparisons, rows = [], []
    for path in sorted((run / "calibration").glob("*.json")):
        system = path.stem
        policy = read_json(path)
        for variant, base in [("arousal", "raw"), ("valence", "raw"), ("arousal_valence", "raw"),
                              ("arousal_valence", "arousal"), ("selected", "raw")]:
            comparisons.append((f"{system} {variant} − {base}", (system, variant), [(system, base)]))
        for i, (axis, correction) in enumerate(zip(DIMENSIONS, ["valence", "arousal"], strict=True)):
            cfg = policy[correction]
            for split in ("dev", "test"):
                before = pred[split, system, "raw"][:, i]
                after = pred[split, system, correction][:, i]
                error = before - gold[split][:, i]
                bias = error.mean()
                offset = cfg["bias"]
                expected = offset ** 2 - 2 * offset * bias
                actual = np.mean((after - gold[split][:, i]) ** 2 - error ** 2)
                rows.append({"system": system, "split": split.upper(), "axis": axis,
                             "dev_joint_offset": offset, "dev_se": cfg["se"], "selected": cfg["apply"],
                             "raw_bias": bias, "corrected_bias": (after - gold[split][:, i]).mean(),
                             "delta_mse_unbounded": expected, "delta_mse_actual": actual,
                             "bounded_rounded_residual": actual - expected})
    variants = ["raw", "arousal", "valence", "arousal_valence"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, split in zip(axs, ("DEV", "TEST"), strict=True):
        for system in ("ensemble_a", "ensemble_b"):
            rows_for_plot = table[(table["system"] == system) & (table["split"] == split)]
            ax.plot(variants, rows_for_plot.set_index("variant").loc[variants, "RMSE_VA"],
                    marker="o", label=system)
        ax.set(title=split, ylabel="RMSE VA")
        ax.tick_params(axis="x", labelrotation=15)
        ax.legend()
    return pd.DataFrame(rows), fig, comparisons


def calibration_transfers(run):
    rows = []
    for path in sorted((run / "calibration").glob("*.json")):
        for direction, check in read_json(path).get("transfer", {}).items():
            for variant in ("raw", "shift", "arousal", "valence", "arousal_valence"):
                if check.get(variant) is not None:
                    rows.append({"system": path.stem, "direction": direction, "variant": variant,
                                 "excluded_overlapping_review_pairs": check["excluded"], **check[variant]})
    return pd.DataFrame(rows)


def analyze(experiment, root):
    (run,) = sorted((experiment / "runs").glob("*/config.json"))
    run = run.parent
    stage = experiment.name[:2]
    written = experiment / "analysis"
    written.mkdir(exist_ok=True)
    table, predictions, gold, reviews, precision, coverage = load_results(
        run, root / "external" / "DimABSA2026")
    tables = {"metrics": table, "precision_audit": precision, "coverage": coverage}
    systems = (["ensemble_a", "ensemble_b"] if stage in ("05", "07") else
               ["baseline"] if stage in ("01", "02") else ["selected"])
    plots = {f"diagnostics_{system}": diagnostics(predictions, gold, system, stage)
             for system in systems}
    history = training(run)
    if not history.empty:
        tables["training"] = history
        plots["training"] = history_plot(history)
    if (run / "cv_results.json").is_file():
        tables["cv"] = pd.DataFrame(read_json(run / "cv_results.json"))
        plots["cv"] = cv_plot(tables["cv"])
    transfer = calibration_transfers(run)
    if not transfer.empty:
        tables["cross_dev_archived"] = transfer
    comparisons = [(f"{system} {variant} − raw", (system, variant), [(system, "raw")])
                   for system in systems for (split, name, variant) in predictions
                   if split == "test" and name == system and variant != "raw"]
    if stage == "05":
        spread, corr, heatmap, comparisons = ensemble_analysis(run, table, predictions, gold)
        tables.update(seed_spread=spread, error_correlations=corr)
        plots["error_correlations"] = heatmap
    if stage == "07":
        tables["shift_transfer"], plots["variant_comparison"], comparisons = va_transfer(
            run, table, predictions, gold)
    test = {(system, variant): pred for (split, system, variant), pred in predictions.items() if split == "test"}
    tables["bootstrap"] = contrasts(review_bootstrap(test, gold["test"], reviews["test"]), comparisons)

    polarity = []
    for (split, system, variant), pred in predictions.items():
        v = gold[split][:, 0]
        for group, mask in (("V < 4", v < 4), ("4 ≤ V < 6", (v >= 4) & (v < 6)), ("V ≥ 6", v >= 6)):
            if np.any(mask):
                polarity.append({"split": split.upper(), "system": system, "variant": variant,
                                 "gold_valence": group, **scores(pred[mask], gold[split][mask])})
    tables["polarity"] = pd.DataFrame(polarity)
    for name, result in tables.items():
        result.to_csv(written / f"{name}.csv", index=False, float_format="%.12g")
    for name, plot in plots.items():
        plot.savefig(written / f"{name}.png", dpi=110)
        plt.close(plot)
    return tables
