"""One-device optimizer-step accumulation and resumable training."""
import gc
import math
from pathlib import Path
import random
import re
import shutil
import time

import numpy as np
import torch

from dimabsa.data import digest
from dimabsa.evaluate import scores, write_json
from .modeling import Batches, load_model, predict, regression_loss, save_model
from .checkpoint import fetch_optional, inventory, load_json, restore_checkpoint, upload_bundle, upload_file
from .recipe import training_recipe


def batch_windows(indices, effective_batch, microbatch):
    for start in range(0, len(indices), effective_batch):
        window = indices[start:start + effective_batch]
        yield [window[i:i + microbatch] for i in range(0, len(window), microbatch)]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def capture_rng():
    name, keys, position, has_gaussian, cached = np.random.get_state()
    return {"python": random.getstate(),
            "numpy": (name, keys.tolist(), position, has_gaussian, cached),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state["python"])
    name, keys, position, has_gaussian, cached = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, has_gaussian, cached))
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def split_hash(dataset):
    return digest([(x.key, x.group, list(va)) for x, va in zip(dataset.inputs, dataset.labels, strict=True)])


def log(path, value):
    with path.open("a", encoding="utf-8") as file:
        file.write(str(value) + "\n")
    print(value, flush=True)


def train_run(path, relative, store, config, train, val=None, phase2=None, resume=True):
    """Return local best model path and metrics; resume only from verified optimizer-step snapshots."""
    from transformers import get_linear_schedule_with_warmup

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    identity = digest({"config": config, "train": split_hash(train),
                       "validation": split_hash(val) if val is not None else None,
                       "phase2": split_hash(phase2) if phase2 is not None else None})
    last_pointer = path / "latest.json"
    storage_key = relative
    if not last_pointer.exists():
        fetch_optional(store, last_pointer, f"{storage_key}/latest.json")
    old = load_json(last_pointer) if last_pointer.exists() else None
    if old and (not resume or old["identity"] != identity):
        raise ValueError(f"{path} already contains a different run. Choose a new run ID.")
    if old and not re.fullmatch(r"step-\d{6,}", old.get("checkpoint", "")):
        raise ValueError(f"{path}: invalid checkpoint pointer")
    snapshot = path / "checkpoints" / old["checkpoint"] if old else None
    if snapshot and (not snapshot.is_dir() or old["inventory"] != inventory(snapshot)):
        restore_checkpoint(store, snapshot, f"{storage_key}/{snapshot.name}", old["inventory"])
    if snapshot and (snapshot / "train.log").is_file() and not (path / "train.log").exists():
        shutil.copy2(snapshot / "train.log", path / "train.log")
    if old and old["epoch"] == config["epochs"]:
        return snapshot / "best", load_json(snapshot / "best_metrics.json")

    write_json(path / "config.json", config)
    write_json(path / "splits.json", {
        "train": split_hash(train), "validation": split_hash(val) if val is not None else None,
        "train_groups": sorted({x.group for x in train.inputs}),
        "validation_groups": sorted({x.group for x in val.inputs}) if val is not None else [],
    })
    seed_all(config["seed"])
    model, tokenizer = load_model(config, snapshot / "last" if snapshot else None)
    parameters = [p for p in model.parameters() if p.requires_grad]
    recipe = config.get("recipe") or training_recipe(config["method"])
    groups = [{"params": parameters, "lr": recipe["lora_lr"]}]
    if config["method"] == "regression":
        groups = [{"params": [p for p in model.backbone.parameters() if p.requires_grad], "lr": recipe["lora_lr"]},
                  {"params": list(model.head.parameters()), "lr": recipe["head_lr"]}]
    optimizer = torch.optim.AdamW(groups, weight_decay=recipe["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=config["profile"] == "t4")
    effective = config["effective_batch"]
    max_examples = config.get("examples_per_epoch")
    validation = val
    epochs = config["epochs"]
    schedule = [train] * epochs
    if phase2 is not None:
        schedule[math.ceil(epochs / 2):] = [phase2] * (epochs // 2)
    epoch_starts = [0]
    for data in schedule:
        windows = math.ceil(min(len(data.inputs), max_examples or len(data.inputs)) / effective)
        epoch_starts.append(epoch_starts[-1] + windows)
    steps = epoch_starts[-1]
    scheduler = get_linear_schedule_with_warmup(optimizer, int(steps * recipe["warmup_fraction"]), steps)
    fallback = train.labels.mean(axis=0).tolist()
    best_score, history, global_step = math.inf, [], 0
    start, offset, prior_loss, prior_tokens, prior_seconds = 0, 0, 0., 0, 0.
    previous = old.get("previous") if old else None
    metrics = load_json(snapshot / "best_metrics.json") if snapshot and (snapshot / "best_metrics.json").exists() else None
    if snapshot:
        state = torch.load(snapshot / "state.pt", weights_only=True, map_location="cpu")
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if scaler.is_enabled():
            scaler.load_state_dict(state["scaler"])
        restore_rng(state["rng"])
        start, global_step = state["epoch"], state["global_step"]
        history, best_score = state["history"], state["best_score"]
        offset = state.get("window", 0)
        prior_loss, prior_tokens, prior_seconds = (state.get("loss_total", 0.), state.get("tokens", 0),
                                                   state.get("seconds", 0.))
        log(path / "train.log", f"Resuming at epoch {start + 1}, after batch {offset}, step {global_step}")

    def checkpoint(epoch, window=0, loss_total=0., tokens=0, seconds=0., new_best=False):
        nonlocal snapshot, previous
        name = f"step-{epoch_starts[epoch] + window:06d}"
        current = path / "checkpoints" / name
        pending = current.with_suffix(".tmp")
        if pending.exists():
            shutil.rmtree(pending)
        save_model(model, tokenizer, config, pending / "last")
        if new_best:
            shutil.copytree(pending / "last", pending / "best")
        elif metrics is not None:
            shutil.copytree(snapshot / "best", pending / "best")
        if metrics is not None:
            write_json(pending / "best_metrics.json", metrics)
        write_json(pending / "history.json", history)
        shutil.copy2(path / "train.log", pending / "train.log")
        torch.save({"epoch": epoch, "window": window, "loss_total": loss_total,
                    "tokens": tokens, "seconds": seconds, "global_step": global_step,
                    "history": history, "best_score": best_score, "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "rng": capture_rng()}, pending / "state.pt")
        if current.exists():
            shutil.rmtree(current)
        pending.rename(current)
        upload_bundle(store, current, f"{storage_key}/{name}")
        pointer = {"epoch": epoch, "window": window, "checkpoint": name,
                   "previous": snapshot.name if snapshot else None, "identity": identity,
                   "inventory": inventory(current)}
        candidate = path / "candidate.json"
        write_json(candidate, pointer)
        upload_file(store, candidate, f"{storage_key}/latest.json")
        candidate.replace(last_pointer)
        obsolete, previous = previous, pointer["previous"]
        snapshot = current
        if obsolete and obsolete not in {name, previous} and re.fullmatch(r"step-\d{6,}", obsolete):
            old_local = current.parent / obsolete
            if old_local.is_dir():
                shutil.rmtree(old_local)
            if store is not None:
                try:
                    store.delete(f"{storage_key}/{obsolete}")
                except Exception as error:
                    log(path / "train.log", f"Старый чекпойнт остался на Диске: {error}")
        print(f"Checkpoint verified | epochs complete {epoch} | batches in next epoch {window} "
              f"| optimizer steps {global_step}", flush=True)

    collate = Batches(tokenizer, config)
    for epoch in range(start, epochs):
        data = schedule[epoch]
        model.train()
        order = np.random.default_rng(config["seed"] + epoch).permutation(len(data.inputs))
        order = order[:max_examples]
        loss_total, tokens = prior_loss, prior_tokens
        start_time = last_checkpoint_time = time.monotonic()
        windows = math.ceil(len(order) / effective)
        remaining = order[offset * effective:]
        for step, window in enumerate(batch_windows(remaining, effective, config["microbatch"]), offset + 1):
            optimizer.zero_grad(set_to_none=True)
            window_size = sum(map(len, window))
            for indices in window:
                va = data.labels[indices]
                batch = collate([data.inputs[i] for i in indices], va)
                batch = {key: value.to(config["device"]) for key, value in batch.items()}
                tokens += int(batch["attention_mask"].sum())
                if config["method"] == "generation":
                    # Equal weight per example across microbatches even when answers differ in length.
                    result = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
                    target = batch["labels"][:, 1:]
                    logits = result.logits[:, :-1].float()
                    per_token = torch.nn.functional.cross_entropy(logits.transpose(1, 2), target,
                                                                  reduction="none")
                    loss = (per_token.sum(1) / (target != -100).sum(1)).mean()
                else:
                    loss = regression_loss(model, batch, torch.as_tensor(va, dtype=torch.float32,
                                               device=config["device"]), config)
                scaler.scale(loss * (len(indices) / window_size)).backward()
                loss_total += float(loss.detach()) * len(indices)
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, recipe["max_gradient_norm"], error_if_nonfinite=not scaler.is_enabled())
            loss_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= loss_scale:
                scheduler.step()
                global_step += 1
            if step == 1 or step % 25 == 0:
                log(path / "train.log", f"Epoch {epoch + 1}/{epochs} | batches {step}/{windows} "
                                           f"| optimizer steps {global_step}")
            now = time.monotonic()
            if step < windows and now - last_checkpoint_time >= config.get("checkpoint_interval_seconds", 1200):
                checkpoint(epoch, step, loss_total, tokens, prior_seconds + now - start_time)
                last_checkpoint_time = time.monotonic()
        entry = {"epoch": epoch + 1, "loss": loss_total / len(order), "global_step": global_step,
                 "examples": len(order), "tokens": tokens, "seconds": prior_seconds + time.monotonic() - start_time}
        if validation is not None:
            prediction, invalid = predict(model, tokenizer, config, validation.inputs, fallback)
            entry.update(scores(prediction, validation.labels), invalid=invalid)
        history.append(entry)
        log(path / "train.log", entry)
        score = entry.get("RMSE_VA", 0.)
        new_best = validation is None or config.get("select_last") or score < best_score
        if new_best:
            best_score = score
            metrics = entry | {"fallback": fallback, "trainable_parameters": sum(p.numel() for p in parameters)}
        checkpoint(epoch + 1, new_best=new_best)
        offset, prior_loss, prior_tokens, prior_seconds = 0, 0., 0, 0.
    write_json(path / "history.json", history)
    write_json(path / "best_metrics.json", metrics)
    del model, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return snapshot / "best", metrics
