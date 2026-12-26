"""Подбор момента остановки на внутренних разбиениях и обучение до выбранной невязки."""
import json
from copy import deepcopy
from dataclasses import replace
from itertools import batched, combinations
from pathlib import Path

import numpy as np
import torch

from .data import EXCLUDED, SEED, english, folds, inner_split, load
from .features import ENCODERS, default_device, inputs
from .metrics import score, select
from .model import ENGLISH, MULTILINGUAL, RECURRENT, Joint, predict

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "output"
SEEDS = (SEED, 152, 167)
BATCH_SIZE = 32
PATIENCE = 4

VARIANTS = ("bio", "conditional", "marked", "noise", "jitter", "span", *RECURRENT)


def build_model(variant):
    if variant not in VARIANTS:
        raise ValueError(variant)
    encoder = variant if variant in ENCODERS else "ru"
    return Joint(variant, ENCODERS[encoder][-1])


def forward(model, rows, data):
    """Убирает разметку и из примеров, и из признаков перед предсказанием."""
    texts = [replace(x, pairs=[]) for x in rows]
    items = [replace(data[x.id], gold={}) for x in rows]
    return predict(model, texts, items)


def epoch_loss(model, samples, optimizer=None):
    model.train(optimizer is not None)
    total = 0.
    with torch.set_grad_enabled(model.training):
        for batch in batched(samples, BATCH_SIZE):
            loss = model.loss(batch)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
            total += loss.item() * len(batch)

    if not np.isfinite(total):
        raise FloatingPointError("Некорректное значение loss")
    return total / len(samples)


def translations(device, encoder):
    result = {}
    for lang in ("ukr", "tat"):
        vectors = inputs(load(lang), device, labeled=True, encoder=encoder)
        for key, item in vectors.items():
            if (lang, key) not in EXCLUDED:
                result.setdefault(key, []).append(item)
    return result


def training_samples(rows, data, translations, additional):
    # Переводы добавляю только для тех ID, которые попали в обучение.
    samples = [data[x.id] for x in rows]
    samples.extend(item for x in rows for item in translations.get(x.id, ()))
    samples.extend(additional)
    return samples


def train(variant, samples, stop_rows, data, seed, device="cpu", target=None, lr=.001):
    """Останавливается по валидации или по заданной невязке на train."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_model(variant).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    use_ema = model.recurrent and variant not in ("lstm_mse", "lstm_distance")
    current = model
    history = []
    best_loss = np.inf

    for epoch in range(1, 81):
        rng.shuffle(samples)
        loss = epoch_loss(model, samples, optimizer)
        history.append({"epoch": epoch, "train_loss": loss})

        model.eval()
        if use_ema:
            # Вклад каждой предыдущей эпохи уменьшается вдвое.
            if epoch == 1:
                current = deepcopy(model).requires_grad_(False)
            else:
                for avg, param in zip(current.parameters(), model.parameters(), strict=True):
                    avg.lerp_(param.detach(), .5)

        if target is not None:
            # На внешнем фолде и полном train останавливаюсь по невязке с внутренних фолдов.
            if loss <= target:
                return current, history, epoch
            continue

        # На валидации считаю только тот критерий, по которому выбираю эпоху.
        if model.recurrent:
            pred = select(forward(current, stop_rows, data), .5)
            history[-1]["val_cf1"] = score(stop_rows, pred)["cf1"]
            residual = 1 - history[-1]["val_cf1"]
        else:
            residual = epoch_loss(current, [data[x.id] for x in stop_rows])
            history[-1]["val_loss"] = residual

        if residual < best_loss:
            best_loss, best_epoch = residual, epoch
            weights = deepcopy(current.state_dict())

        if epoch - best_epoch >= PATIENCE:
            model.load_state_dict(weights)
            return model, history, best_epoch

    raise RuntimeError("Обучение не сошлось, проверь кривые и learning rate")


def folder(variant, seed=SEED):
    return OUTPUT_DIR / variant / str(seed)


def name(held):
    return "fold_" + "".join(map(str, held)) if held else "final"


def target_loss(variant, held):
    """Медиана невязок с разбиений, где исключены все фолды из held."""
    losses = []
    for other in combinations(range(5), len(held) + 1):
        if set(held) <= set(other):
            path = folder(variant) / f"{name(other)}.json"
            run = json.loads(path.read_text())
            losses.append(run["history"][run["best_epoch"]-1]["train_loss"])
    return float(np.median(losses))


def pending_runs(variant, seeds, final):
    # На внутренних разбиениях оцениваю невязку один раз, с основным сидом.
    jobs = [(SEED, pair) for pair in combinations(range(5), 2)]
    splits = [(i,) for i in range(5)]
    if final:
        splits.append(())
    jobs.extend((seed, held) for seed in dict.fromkeys((SEED, *seeds)) for held in splits)
    for seed, held in jobs:
        path = folder(variant, seed) / f"{name(held)}.json"
        if not path.exists() or (len(held) < 2 and not path.with_suffix(".pt").exists()):
            yield seed, held, path


def run(variant, seeds=(SEED,), final=False, device=None):
    jobs = list(pending_runs(variant, seeds, final))
    if not jobs:
        return

    device = device or default_device()
    rows = load()
    ids = folds(rows)
    encoder = variant if variant in ENCODERS else "ru"
    data = inputs(rows, device, encoder, labeled=True)
    extra = translations(device, encoder) if variant in MULTILINGUAL else {}
    additional = inputs(english(), device, labeled=True).values() if variant in ENGLISH else ()

    for seed, held, path in jobs:
        available = [x for x in rows if ids[x.id] not in held]
        valid = [x for x in rows if ids[x.id] in held]

        if len(held) == 2:
            fit, stop = inner_split(available)
            target = None
        else:
            fit, stop = available, []
            target = target_loss(variant, held)

        samples = training_samples(fit, data, extra, additional)
        net, history, best = train(variant, samples, stop, data, seed, device, target)

        result = {
            "variant": variant, "seed": seed, "held": held, "target": target,
            "train": [x.id for x in fit], "stop": [x.id for x in stop],
            "ids": [x.id for x in valid], "history": history, "best_epoch": best,
        }

        path.parent.mkdir(exist_ok=True, parents=True)
        if valid:
            result["pairs"] = forward(net, valid, data)
        if len(held) < 2:
            torch.save(net.state_dict(), path.with_suffix(".pt"))
        path.with_suffix(".tmp").write_text(json.dumps(result, ensure_ascii=False))
        path.with_suffix(".tmp").replace(path)


def trained(variant, seed=SEED, held=()):
    path = folder(variant, seed) / f"{name(held)}.pt"
    model = build_model(variant)
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return model.eval()
