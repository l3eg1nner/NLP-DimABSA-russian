"""Full-precision scoring and verification against the official evaluator."""
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from .data import jsonl


def scores(pred, gold):
    pred, gold = np.asarray(pred), np.asarray(gold)
    if pred.shape != gold.shape or pred.ndim != 2 or pred.shape[1] != 2 or not len(pred):
        raise ValueError(f"Expected matching nonempty VA matrices: {pred.shape}, {gold.shape}")
    if not np.isfinite(pred).all() or not np.isfinite(gold).all():
        raise ValueError("Nonfinite VA")
    error = pred - gold
    mse = (error ** 2).mean(axis=0)
    result = {"RMSE_VA": float(np.sqrt(mse.sum())), "n": len(pred)}
    for index, name in enumerate(("V", "A")):
        x, y = pred[:, index], gold[:, index]
        result.update({f"RMSE_{name}": float(np.sqrt(mse[index])),
                       f"bias_{name}": float(error[:, index].mean()),
                       f"PCC_{name}": float(np.corrcoef(x, y)[0, 1])
                       if len(x) > 1 and np.ptp(x) and np.ptp(y) else None})
    return result


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                       encoding="utf-8")
    pending.replace(path)


def write_predictions(path, inputs, prediction):
    records, precise = defaultdict(list), []
    seen = set()
    for x, (v, a) in zip(inputs, prediction, strict=True):
        if x.key in seen or not np.isfinite([v, a]).all():
            raise ValueError(f"Duplicate key or invalid prediction {x.key}")
        seen.add(x.key)
        v, a = map(float, np.clip([v, a], 1, 9))
        records[x.id].append({"Aspect": x.aspect, "VA": f"{v:.2f}#{a:.2f}"})
        precise.append({"key": x.key, "va": [v, a]})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for id_, values in records.items():
            file.write(json.dumps({"ID": id_, "Aspect_VA": values}, ensure_ascii=False) + "\n")
    write_json(path.with_suffix(".full.json"), precise)


def official(root, predictions, gold, log):
    prediction_map = {}
    for row in jsonl(predictions):
        for item in row["Aspect_VA"]:
            key = row["ID"], item["Aspect"].lower()
            if key in prediction_map:
                raise ValueError(f"Duplicate prediction {key}")
            prediction_map[key] = list(map(float, item["VA"].split("#")))
    pairs, labels, keys = [], [], set()
    for row in jsonl(gold):
        for item in row["Aspect_VA"]:
            key = row["ID"], item["Aspect"].lower()
            keys.add(key)
            pairs.append(prediction_map[key])
            labels.append(list(map(float, item["VA"].split("#"))))
    if keys != prediction_map.keys():
        raise ValueError("Official gold/prediction keys differ")
    result = subprocess.run([sys.executable, str(Path(root) / "evaluation_script/metrics_subtask_1_2_3.py"),
                             "-t", "1", "-p", str(predictions), "-g", str(gold)],
                            capture_output=True, text=True)
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(result.stdout + result.stderr, encoding="utf-8")
    result.check_returncode()
    # SciPy may print NumPy scalar reprs. Parse only the numeric RMSE field.
    import re
    match = re.search(r"'RMSE_VA': (?:np\.float64\()?([0-9.eE+-]+)", result.stdout)
    expected = scores(pairs, labels)
    if not match or not np.isclose(float(match[1]), expected["RMSE_VA"], atol=1e-10):
        raise ValueError(f"Official scoring disagrees with local scoring. See {log}")
    return expected | {"RMSE_VA": float(match[1])}
