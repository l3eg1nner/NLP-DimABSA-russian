"""Выбор размера файла на train. Сдвиги V/A по dev, затем официальный test на трех языках."""
import argparse
import json
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import torch

from .data import LANGS, SEED, folds, load
from .features import inputs
from .infer import INT4_GROUPS, encoder, export
from .metrics import adjust, calibration, official, score
from .train import OUTPUT_DIR, SEEDS, forward, run, trained
from .validation import calibrate, decode, evaluate, select_pairs

TOLERANCE = .005
VARIANT = "botheng"
FOLDERS = {VARIANT: "", "layereng": "simple", "mixedeng": "mixed_models"}


def compare_formats(variant=VARIANT, folder=OUTPUT_DIR):
    run(variant, SEEDS, final=True)
    rows = load()
    params = calibrate(variant, rows, folds(rows), logits=True, keep_one=False)
    head = trained(variant)
    zeros = dict.fromkeys(LANGS, 0.)
    results = []

    for mode in ("fp32", "int8", *INT4_GROUPS):
        model, state = encoder(mode)
        # Размер настоящего файла, включая масштабы и голову. Токенизатор лежит отдельно.
        with TemporaryDirectory() as tmp:
            export(tmp, model, state, head, params, zeros, zeros.copy())
            size = (Path(tmp) / "model.pt").stat().st_size

        data = inputs(rows, model=model) if mode != "fp32" else None
        del model, state
        cv = evaluate(variant, SEEDS, data=data, logits=True, keep_one=False)
        results.append(cv.assign(precision_weights=mode, mb=size / 1e6))

    table = pd.concat(results, ignore_index=True)
    folder.mkdir(exist_ok=True, parents=True)
    table.to_csv(folder / "formats.csv", index=False)
    return table


def choose(table):
    """Выбирает самый маленький файл в пределах допуска по cF1 на CV."""
    means = table.groupby("precision_weights")[["cf1", "mb"]].mean()
    eligible = means.cf1 >= means.loc["fp32", "cf1"] - TOLERANCE
    return means.loc[eligible, "mb"].idxmin()


def final(mode, variant=VARIANT, folder=OUTPUT_DIR, selection="Минимальный размер в пределах 0.005 от FP32 по CV"):
    rows = load()
    params = calibrate(variant, rows, folds(rows), logits=True, keep_one=False)
    model, state = encoder(mode)
    heads = {seed: trained(variant, seed) for seed in SEEDS}

    shifts = {seed: {} for seed in SEEDS}
    shifts_v = {seed: {} for seed in SEEDS}
    for lang in LANGS:
        dev = load(lang, "dev")
        data = inputs(dev, model=model)
        for seed, head in heads.items():
            pred = decode(dev, forward(head, dev, data), params)
            shifts_v[seed][lang], shifts[seed][lang] = calibration(dev, pred)

    out = folder / "test"
    out.mkdir(exist_ok=True, parents=True)
    config = {"variant": variant, "precision": mode, "params": params, "shifts": shifts,
              "shifts_v": shifts_v, "threads": torch.get_num_threads()}
    (out / "config.json").write_text(json.dumps(config, indent=2))

    results = []
    for lang in LANGS:
        test = load(lang, "test")
        data = inputs(test, model=model)
        for seed, head in heads.items():
            pairs = select_pairs(test, forward(head, test, data), params)
            a, v = shifts[seed][lang], shifts_v[seed][lang]
            for key, shift, shift_v in [("raw", 0., 0.), ("dev", a, 0.), ("dev_va", a, v)]:
                pred = adjust(pairs, shift, shift_v)
                path = out / f"{lang}_{seed}_{key}.jsonl"
                value = official(lang, test, pred, path)
                results.append({"date": date.today(), "seed": seed, "lang": lang,
                                "version": f"{variant}_logit_{mode}", "mode": key,
                                "shift": shift, "shift_v": shift_v, "official": value,
                                **score(test, pred), "selection": selection})

    export(folder / "model", model, state, heads[SEED], params, shifts[SEED], shifts_v[SEED])
    table = pd.DataFrame(results)
    table.to_csv(out / "scores.csv", index=False)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=FOLDERS, default=VARIANT)
    variant = parser.parse_args().variant
    folder = OUTPUT_DIR / FOLDERS[variant]
    formats = compare_formats(variant, folder)
    selected = choose(formats)
    best = formats.groupby("precision_weights").cf1.mean().idxmax()
    print("По CV выбрал", best, "по качеству и", selected, "по размеру", flush=True)
    if best != selected:
        quality = final(best, variant, folder / "quality", "Максимальный средний cF1 по CV")
        print(quality.groupby(["lang", "mode"]).cf1.agg(["mean", "std"]).round(4))
    print(final(selected, variant, folder).groupby(["lang", "mode"]).cf1.agg(["mean", "std"]).round(4))
