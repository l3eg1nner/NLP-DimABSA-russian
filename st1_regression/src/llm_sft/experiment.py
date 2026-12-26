"""Artifact-based experiment protocol shared between CLI and notebooks."""
from collections import defaultdict
from datetime import datetime, timezone
import csv
import gc
import importlib.metadata
import re
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

from dimabsa import shift as cal
from .config import CPU_STAGES, STAGES, definition
from dimabsa.data import (CORPORA, DATA_REVISION, TRANSLATIONS, audit, digest,
                   exclude_heldout_train, fold_manifest, load, source, split_train)
from dimabsa.evaluate import official, scores, write_json, write_predictions
from .checkpoint import (fetch_file, fetch_optional, inventory, load_json, pack_results,
                         publish_results, sha256, upload_bundle, upload_file)
from .recipe import training_recipe

TELEAI = dict(zip(CORPORA, [1.2425, 1.2139, .6581, .5561, 1.2456, 1.3234,
                           1.7662, .4866, .6103, .9265], strict=True))
PAI = dict(zip(TRANSLATIONS, [1.2190, 1.1888, 1.5294], strict=True))
RUS = TRANSLATIONS[:1]
# Stage 07 variants: which of the two DEV constants each one subtracts.
VA_SHIFTS = {"raw": (), "arousal": ("arousal",), "valence": ("valence",),
             "arousal_valence": ("arousal", "valence")}


def apply_va_shift(raw, policy, dimensions):
    bias = {name: policy[name]["bias"] if name in dimensions else 0. for name in ("arousal", "valence")}
    return cal.shift(raw, bias["arousal"], bias["valence"])


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def check_dataset(root):
    if not (root / ".git").exists() or git(root, "rev-parse", "HEAD") != DATA_REVISION:
        raise ValueError(f"Expected clean official data checkout {DATA_REVISION} at {root}")
    remote = git(root, "remote", "get-url", "origin").lower().removesuffix(".git")
    if remote != "https://github.com/dimabsa/dimabsa2026" or git(root, "status", "--porcelain"):
        raise ValueError("Check official dataset remote and working tree")


def preflight(root, profile, gpu, stage=1):
    check_dataset(root)
    versions = {name: importlib.metadata.version(name) for name in
                ("numpy", "scipy", "scikit-learn", "transformers", "peft", "torch")}
    result = {"python": sys.version.split()[0], "versions": versions, "profile": profile,
              "disk_free_bytes": shutil.disk_usage(Path.cwd()).free}
    if gpu:
        from .hardware import gpu_status

        result.update(gpu_status(profile, stage))
        if profile in {"l4", "t4"}:
            result["versions"]["bitsandbytes"] = importlib.metadata.version("bitsandbytes")
    return result


def predictions_from(path, inputs, subset=False):
    data = {}
    for row in load_json(path):
        key = tuple(row["key"])
        if key in data:
            raise ValueError(f"Duplicate stored prediction {key}")
        data[key] = row["va"]
    keys = [x.key for x in inputs]
    if not set(keys).issubset(data) or (not subset and set(keys) != data.keys()):
        raise ValueError(f"Stored prediction keys differ: {path}")
    values = np.asarray([data[key] for key in keys], dtype=float)
    if values.shape != (len(keys), 2) or not np.isfinite(values).all() or not ((1 <= values) & (values <= 9)).all():
        raise ValueError(f"Invalid VA in stored predictions: {path}")
    return values


def compare_backbones(rows, models):
    changes = []
    means = {}
    for model in models:
        means[model] = float(np.mean([r["score"] for r in rows if r["candidate"] == model]))
    for fold in sorted({r["fold"] for r in rows}):
        matched = []
        seeds = {row["seed"] for row in rows if row["fold"] == fold}
        for seed in sorted(seeds):
            a, b = [next(row["score"] for row in rows if
                         (row["candidate"], row["fold"], row["seed"]) == (model, fold, seed))
                    for model in models]
            matched.append(b - a)
        changes.append({"fold": fold, "paired_by_seed": matched, "mean": float(np.mean(matched))})
    accepted = len(changes) == 5 and means[models[1]] < means[models[0]] and sum(
        item["mean"] < 0 for item in changes) >= 4
    return (models[1] if accepted else models[0]), changes


def paired_difference(raw, alternative, gold):
    errors = np.stack([((v - gold.labels) ** 2).sum(1) for v in (raw, alternative)], axis=1)

    def contrast(values):
        baseline, comparison = np.sqrt(values.mean(0))
        return comparison - baseline

    draws = cal.grouped_bootstrap(errors, [x.group for x in gold.inputs], contrast)
    return {"delta_rmse": float(contrast(errors)), "ci95": np.quantile(draws, [.025, .975]).tolist()}


def rmse_interval(pred, gold):
    errors = ((pred - gold.labels) ** 2).sum(1)
    draws = cal.grouped_bootstrap(errors, [x.group for x in gold.inputs], lambda x: np.sqrt(x.mean()))
    return np.quantile(draws, [.025, .975]).tolist()


def load_dependency(output, storage, stage, run_id):
    if not run_id or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", run_id):
        raise ValueError(f"Supply a completed run ID for stage {stage}")
    relative = f"{STAGES[stage]}/{run_id}"
    path = output / relative
    for name in ("config.json", "manifest.json", "COMPLETED.json"):
        if not (path / name).exists():
            try:
                fetch_file(storage, path / name, f"{relative}/{name}")
            except FileNotFoundError as error:
                raise RuntimeError(f"Этап {stage:02d}: завершённый запуск {run_id} не найден "
                                   f"в {relative}. Запустите обязательный предыдущий этап "
                                   "в том же хранилище.") from error
    marker = load_json(path / "COMPLETED.json")
    if not marker["completed"] or marker["manifest_sha256"] != sha256(path / "manifest.json"):
        raise ValueError(f"Dependency {relative} failed completion/manifest verification")
    dependency_artifact(storage, (path, relative), "config.json")
    if load_json(path / "config.json")["dataset_revision"] != DATA_REVISION:
        raise ValueError(f"Dependency {relative} uses another dataset revision")
    return path, relative


def dependency_artifact(storage, dependency, name):
    path, relative = dependency
    file = path / name
    info = load_json(path / "manifest.json")["artifacts"][name]
    if not file.exists():
        fetch_file(storage, file, f"{relative}/{name}")
    if sha256(file) != info["sha256"]:
        raise ValueError(f"Artifact checksum mismatch: {file}")
    return file


class Experiment:
    def __init__(self, stage, run_id, options, dependencies, storage, output, data_root):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", run_id):
            raise ValueError("Use a portable run ID containing letters, digits, hyphens or underscores")
        self.stage, self.run_id, self.options, self.dependencies = stage, run_id, options, dependencies
        self.store = storage
        self.output, self.root = Path(output).resolve(), Path(data_root).resolve()
        self.relative = f"{STAGES[stage]}/{run_id}"
        self.remote_root = f"{self.store.root}/{self.relative}" if self.store else self.relative
        self.path = self.output / self.relative
        self.smoke = options["mode"] == "smoke"
        self.path.mkdir(parents=True, exist_ok=True)
        stable_options = {key: value for key, value in options.items()
                          if key not in {"resume", "active_seeds"} and not (stage in (3, 4) and key in {"folds", "seeds"})}
        self.identity = {"options": stable_options, "dependencies": dependencies,
                         "dataset_revision": DATA_REVISION, "code_revision": git(Path.cwd(), "rev-parse", "HEAD")}
        existing = self.path / "config.json"
        if existing.exists() and load_json(existing) != self.identity:
            raise ValueError("Run ID already used for a different configuration")
        write_json(existing, self.identity)

    def dependency(self, stage):
        return load_dependency(self.output, self.store, stage, self.dependencies.get(str(stage)))

    def artifact(self, dependency, name):
        return dependency_artifact(self.store, dependency, name)

    def completed(self):
        marker = self.path / "COMPLETED.json"
        if not marker.exists() and self.store is not None:
            if not fetch_optional(self.store, marker, f"{self.relative}/COMPLETED.json"):
                return False
            try:
                fetch_file(self.store, self.path / "manifest.json", f"{self.relative}/manifest.json")
                manifest = self.path / "manifest.json"
                if sha256(manifest) != load_json(marker)["manifest_sha256"]:
                    raise ValueError("Completion marker and remote manifest disagree")
                contents = load_json(manifest)["artifacts"]
                if sha256(self.path / "config.json") != contents["config.json"]["sha256"]:
                    raise ValueError("Remote run ID already used for a different configuration")
                self.artifact((self.path, self.relative), "results.csv")
                self.artifact((self.path, self.relative), f"{self.run_id}_results.zip")
            except Exception:
                marker.unlink()
                raise
        if not marker.exists():
            return False
        if sha256(self.path / "manifest.json") != load_json(marker)["manifest_sha256"]:
            raise ValueError("Completion marker and manifest disagree")
        print(f"Completed run already available: {self.remote_root}", flush=True)
        return True

    def upstream_selection(self, stage):
        dep = self.dependency(stage)
        choice = load_json(self.artifact(dep, "selection.json"))
        model = choice["selected_model"]
        if self.options["model_revisions"].get(model) != choice["selected_revision"]:
            raise ValueError(f"Pin {model} to stage {stage}'s selected revision {choice['selected_revision']}")
        return choice

    def dataset(self, corpora):
        data = load(self.root, corpora, "train", self.options["aggregate"])
        if not self.options["reference"]:
            data = exclude_heldout_train(self.root, data)
        if self.smoke:
            ids = {x.id for x in data.inputs if x.corpus == RUS[0]}
            subset = set(sorted(ids)[:96])
            data = data.select([x.corpus not in TRANSLATIONS or x.id in subset for x in data.inputs])
        return data

    def config(self, model, method, seed, epochs, budget=None):
        revisions = self.options["model_revisions"]
        if model not in revisions:
            raise ValueError(f"Supply a pinned model revision for {model}")
        return {key: self.options[key] for key in
                ("profile", "device", "microbatch", "effective_batch", "eval_batch",
                 "max_length", "checkpointing", "rdrop", "pgd")} | {
            "model": model, "model_revision": revisions[model], "method": method,
            "seed": seed, "epochs": 1 if self.smoke else epochs,
            "examples_per_epoch": 64 if self.smoke else budget,
            "code_revision": self.identity["code_revision"], "recipe": training_recipe(method),
            "checkpoint_interval_seconds": self.options.get("checkpoint_interval_seconds", 1200),
        }

    def train(self, name, config, train, val=None, phase2=None):
        from .train import train_run

        path, metrics = train_run(self.path / "runs" / name, f"{self.relative}/checkpoints/{name}",
                                  self.store, config, train, val, phase2,
                                  resume=self.options["resume"])
        return {"config": config, "checkpoint": str(path.relative_to(self.path)),
                "metrics": metrics, "id": name}

    def infer(self, model, file, inputs):
        self.infer_missing(model, [(file, inputs)])
        return predictions_from(file.with_suffix(".full.json"), inputs)

    def infer_missing(self, model, targets):
        import torch
        from .modeling import load_model, predict

        pending = [(file, inputs) for file, inputs in targets if not file.with_suffix(".full.json").exists()]
        if not pending:
            return
        config = model["config"]
        weights, tokenizer = load_model(config, self.path / model["checkpoint"])
        adapter = weights if config["method"] == "generation" else weights.backbone
        _, count = adapter.get_nb_trainable_parameters()
        if config["method"] == "regression":
            count += sum(p.numel() for p in weights.head.parameters())
        for file, inputs in pending:
            started = time.monotonic()
            values, invalid = predict(weights, tokenizer, config, inputs, model["metrics"]["fallback"])
            write_predictions(file, inputs, values)
            metadata = {"invalid": invalid, "invalid_rate": invalid / len(inputs),
                        "seconds": time.monotonic() - started, "parameters": count}
            write_json(file.with_suffix(".inference.json"), metadata)
        del adapter, weights
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def prediction_path(self, model, corpus, split):
        return self.path / "predictions" / "individual" / model["id"] / corpus / f"{split}_raw.jsonl"

    def evaluate(self, section, split, corpus, variant, pred):
        # The prediction file is written before the official gold scores are parsed.
        inputs = load(self.root, (corpus,), split, labels=False)
        file = self.path / "predictions" / section / corpus / f"{split}_{variant}.jsonl"
        write_predictions(file, inputs, pred)
        gold = load(self.root, (corpus,), split)
        log = self.path / "metrics" / "official_evaluation" / section / corpus / f"{split}_{variant}.log"
        evaluator_start = time.monotonic()
        result = official(self.root, file, source(self.root, corpus, split), log)
        elapsed = time.monotonic() - evaluator_start
        precise = scores(pred, gold.labels)
        record = {"model": section, "split": split, "corpus": corpus, "variant": variant,
                  "teleai_test_reference": TELEAI[corpus], "pai_test_reference": PAI.get(corpus),
                  **result, "full_precision": precise, "artifact": str(file.relative_to(self.path)),
                  "evaluation_seconds": elapsed, "run_id": self.run_id,
                  "recorded_at": datetime.now(timezone.utc).isoformat(),
                  "code_revision": self.identity["code_revision"]}
        if corpus == RUS[0]:
            record["polarity"] = {
                name: scores(pred[mask], gold.labels[mask]) if mask.any() else None
                for name, mask in (("negative_v_lt_4", gold.labels[:, 0] < 4),
                                   ("middle_v_4_to_6", (gold.labels[:, 0] >= 4) & (gold.labels[:, 0] < 6)),
                                   ("positive_v_ge_6", gold.labels[:, 0] >= 6))
            }
        print(f"{split} {section} {corpus} {variant}: {result['RMSE_VA']:.4f}", flush=True)
        return record

    def dev_pairs(self, predict_dev):
        """Both rus DEV sets: per-set gold and predictions, then unique pairs with averaged labels."""
        gold = {s: load(self.root, RUS, s) for s in ("dev", "dev2")}
        pred = {s: predict_dev(s, data.inputs) for s, data in gold.items()}
        unique, labels = {}, defaultdict(list)
        for split, data in gold.items():
            for x, p, va in zip(data.inputs, pred[split], data.labels, strict=True):
                if x.key in unique and unique[x.key][0].text != x.text:
                    raise ValueError(f"Conflicting DEV texts for {x.key}")
                unique[x.key] = (x, p)
                labels[x.key].append(va)
        pooled = (np.array([p for _, p in unique.values()]),
                  np.array([np.mean(labels[key], axis=0) for key in unique]),
                  [x.group for x, _ in unique.values()])
        return gold, pred, pooled, sum(len(a) > 1 for a in labels.values())

    def fit_shift(self, section, predict_dev):
        gold, pred, pooled, overlapping = self.dev_pairs(predict_dev)
        policy = cal.fit_shift(*pooled)
        transfers = {}
        for a, b in (("dev", "dev2"), ("dev2", "dev")):
            fit = cal.fit_shift(pred[a], gold[a].labels, [x.group for x in gold[a].inputs])
            fit_groups = {x.group for x in gold[a].inputs}
            mask = np.array([x.group not in fit_groups for x in gold[b].inputs])
            transfers[f"{a}_to_{b}"] = {"fit": fit, "excluded": int((~mask).sum()),
                "raw": scores(pred[b][mask], gold[b].labels[mask]) if mask.any() else None,
                "shift": scores(cal.shift(pred[b][mask], fit["bias"]), gold[b].labels[mask])
                if mask.any() else None}
        policy |= {"fit_split": "rus DEV ST1 and ST2", "overlapping_pairs": overlapping,
                   "transfer": transfers, "small_bias": abs(policy["bias"]) < .2}
        write_json(self.path / "calibration" / f"{section}.json", policy)
        return policy

    def fit_va_shift(self, section, predict_dev):
        """Independent DEV constants for valence and arousal. Each has its own 3 SE rule."""
        gold, pred, pooled, overlapping = self.dev_pairs(predict_dev)

        def fit(prediction, labels, groups):
            return {name: cal.fit_shift(prediction, labels, groups, axis=axis)
                    for axis, name in enumerate(("valence", "arousal"))}

        policy = fit(*pooled)
        transfers = {}
        for a, b in (("dev", "dev2"), ("dev2", "dev")):
            constants = fit(pred[a], gold[a].labels, [x.group for x in gold[a].inputs])
            fit_groups = {x.group for x in gold[a].inputs}
            mask = np.array([x.group not in fit_groups for x in gold[b].inputs])
            transfers[f"{a}_to_{b}"] = {"fit": constants, "excluded": int((~mask).sum())} | {
                variant: scores(apply_va_shift(pred[b][mask], constants, dimensions), gold[b].labels[mask])
                if mask.any() else None for variant, dimensions in VA_SHIFTS.items()}
        policy |= {"selected": [name for name in ("arousal", "valence") if policy[name]["apply"]],
                   "fit_split": "rus DEV ST1 and ST2", "overlapping_pairs": overlapping, "transfer": transfers}
        write_json(self.path / "calibration" / f"{section}.json", policy)
        return policy

    def variants(self, raw, policy, corpus):
        yield "raw", raw
        if "linear" in policy:
            yield "linear", cal.linear(raw, policy["linear"])
        if corpus != RUS[0] or "bias" not in policy:
            return
        corrected = cal.shift(raw, policy["bias"])
        yield "shift", corrected
        yield "selected", corrected if policy["apply"] else raw
        if "sinkhorn" in policy:
            yield "sinkhorn", cal.sinkhorn(raw, self.dataset(RUS).labels,
                                            epsilon=policy["sinkhorn"]["epsilon"],
                                            iterations=policy["sinkhorn"]["iterations"])

    def store_metrics(self, split, records):
        write_json(self.path / "metrics" / f"{split}.json", records)

    def prepare(self):
        self.prepare_training()
        self.prepare_dev()

    def prepare_training(self, storage_checked=False):
        if self.completed() or (self.path / "trained.json").is_file():
            return
        check_dataset(self.root)
        if self.store is not None and not storage_checked:
            self.store.self_check(need_bytes=0)
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as temp:
            existing = Path(temp) / "config.json"
            if fetch_optional(self.store, existing, f"{self.relative}/config.json"):
                if load_json(existing) != self.identity:
                    raise ValueError(f"{self.relative} уже существует с другим SHA или профилем. "
                                     "Возобновите с прежними настройками или используйте новый RUN_ID.")
            else:
                upload_file(self.store, self.path / "config.json", f"{self.relative}/config.json")
        write_json(self.path / "environment.json", preflight(
            self.root, self.options["profile"], self.stage not in CPU_STAGES and self.options["device"] == "cuda", self.stage))
        write_json(self.path / "data_audit.json", audit(self.root))
        folds = fold_manifest(self.root)
        write_json(self.path / "splits" / "folds.json", {"folds": folds, "sha256": digest(folds)})
        if self.stage in CPU_STAGES:
            dependency = self.dependency({2: 1, 7: 5}[self.stage])
            self.artifact(dependency, "selection.json")
            write_json(self.path / "trained.json", {"identity": digest(self.identity)})
            return
        selection, groups, corpora = self.select_and_train(folds)
        if selection.get("partial"):
            write_json(self.path / "partial.json", selection)
            upload_file(self.store, self.path / "partial.json", f"{self.relative}/partial.json")
            return
        (self.path / "partial.json").unlink(missing_ok=True)
        write_json(self.path / "trained.json",
                   {"selection": selection, "groups": groups, "corpora": corpora,
                    "identity": digest(self.identity)})

    def prepare_dev(self):
        if self.completed() or (self.path / "partial.json").exists() or (self.path / "selection.json").exists():
            return
        trained = load_json(self.path / "trained.json")
        if trained["identity"] != digest(self.identity):
            raise ValueError("DEV configuration differs from the training run")
        if self.stage == 2:
            self.prepare_calibration()
            return
        if self.stage == 7:
            self.prepare_va_calibration()
            return
        selection, groups, corpora = (trained[key] for key in ("selection", "groups", "corpora"))
        records, policies = [], {}
        dev_sources = {(corpus, "dev"): load(self.root, (corpus,), "dev", labels=False) for corpus in corpora}
        dev_sources[RUS[0], "dev2"] = load(self.root, RUS, "dev2", labels=False)
        for members in groups.values():
            for member in members:
                self.infer_missing(member, [(self.prediction_path(member, corpus, split), inputs)
                                            for (corpus, split), inputs in dev_sources.items()])
        for name, members in groups.items():
            def predict_dev(split, inputs):
                predictions = [self.dev_prediction(model, RUS[0], split, inputs) for model in members]
                return np.mean(predictions, axis=0)

            policy = self.fit_shift(name, predict_dev)
            if self.stage == 1:
                val_path = self.path / "validation_predictions" / "baseline.json"
                val = load_json(val_path)
                policy["linear"] = cal.fit_linear(np.asarray(val["prediction"]), np.asarray(val["gold"]))
                write_json(self.path / "calibration" / f"{name}.json", policy)
            policies[name] = policy
            for corpus in corpora:
                inputs = load(self.root, (corpus,), "dev", labels=False)
                values = [self.dev_prediction(m, corpus, "dev", inputs) for m in members]
                if self.stage == 5:
                    for m, value in zip(members, values, strict=True):
                        records.append(self.evaluate(m["id"], "dev", corpus, "raw", value))
                raw = np.mean(values, axis=0)
                for variant, values in self.variants(raw, policy, corpus):
                    records.append(self.evaluate(name, "dev", corpus, variant, values))
        self.store_metrics("dev", records)
        write_json(self.path / "selection.json", selection | {
            "selected_revision": self.options["model_revisions"][selection["selected_model"]],
            "groups": groups, "corpora": corpora, "policies": policies, "identity": digest(self.identity)})

    def dev_prediction(self, model, corpus, split, inputs):
        path = self.prediction_path(model, corpus, split)
        return predictions_from(path.with_suffix(".full.json"), inputs)

    def prepare_calibration(self):
        dependency = self.dependency(1)
        source_run = load_json(self.artifact(dependency, "selection.json"))
        name = "baseline"

        def archived_dev(split, inputs):
            artifact = self.artifact(dependency, f"predictions/individual/baseline/{RUS[0]}/{split}_raw.full.json")
            return predictions_from(artifact, inputs)

        policy = self.fit_shift(name, archived_dev) | {
            "linear": source_run["policies"][name]["linear"],
            "sinkhorn": {"epsilon": 1., "iterations": 10000, "target": "cleaned rus TRAIN"},
        }
        raw = self.baseline_predictions(dependency, "dev")
        records = [self.evaluate(name, "dev", RUS[0], variant, pred)
                   for variant, pred in self.variants(raw, policy, RUS[0])]
        self.store_metrics("dev", records)
        write_json(self.path / "calibration" / "baseline.json", policy)
        write_json(self.path / "selection.json",
                   {"baseline": str(dependency[1]), "policies": {name: policy},
                    "reason": "Arousal shift gated by predeclared grouped bootstrap rule",
                    "identity": digest(self.identity)})

    def prepare_va_calibration(self):
        dependency = self.dependency(5)
        source_run = load_json(self.artifact(dependency, "selection.json"))
        ensembles = {name: [member["id"] for member in members]
                     for name, members in source_run["groups"].items()}
        # Single models first, then the ensembles of stage 05 with the same members.
        systems = {seed: [seed] for members in ensembles.values() for seed in members} | ensembles
        policies, records = {}, []
        for name, members in systems.items():
            policy = self.fit_va_shift(name, lambda split, _: self.system_predictions(dependency, members, split))
            # The arousal constant of an ensemble must be the one stage 05 already used.
            if name in ensembles and not np.isclose(policy["arousal"]["bias"],
                                                    source_run["policies"][name]["bias"], atol=1e-9):
                raise ValueError(f"{name}: arousal shift differs from stage 05")
            policies[name] = policy
            for dimension in ("arousal", "valence"):
                fit = policy[dimension]
                print(f"dev {name} {dimension}: bias {fit['bias']:+.3f}, SE {fit['se']:.3f}, "
                      f"{'применяется' if fit['apply'] else 'не применяется'}", flush=True)
            raw = self.system_predictions(dependency, members, "dev")
            records += self.evaluate_va_shifts(name, "dev", raw, policy)
        self.store_metrics("dev", records)
        write_json(self.path / "selection.json",
                   {"source": str(dependency[1]), "systems": systems, "policies": policies,
                    "reason": "Valence and arousal shifts, each gated by |bias| > 3 SE on both rus DEV sets",
                    "identity": digest(self.identity)})

    def system_predictions(self, dependency, members, split):
        inputs = load(self.root, RUS, split, labels=False)
        return np.mean([predictions_from(self.artifact(
            dependency, f"predictions/individual/{member}/{RUS[0]}/{split}_raw.full.json"), inputs)
            for member in members], axis=0)

    def evaluate_va_shifts(self, name, split, raw, policy):
        variants = VA_SHIFTS | {"selected": tuple(policy["selected"])}
        return [self.evaluate(name, split, RUS[0], variant, apply_va_shift(raw, policy, dimensions))
                for variant, dimensions in variants.items()]

    def test_va_shifts(self, selected):
        dependency = self.dependency(5)
        gold = load(self.root, RUS, "test")
        records, intervals = [], {}
        for name, members in selected["systems"].items():
            policy = selected["policies"][name]
            raw = self.system_predictions(dependency, members, "test")
            records += self.evaluate_va_shifts(name, "test", raw, policy)
            pred = {variant: apply_va_shift(raw, policy, dimensions) for variant, dimensions in
                    (VA_SHIFTS | {"selected": tuple(policy["selected"])}).items()}
            intervals[name] = {
                "selected_rmse_ci95": rmse_interval(pred["selected"], gold),
                "contrasts": {f"{b} minus {a}": paired_difference(pred[a], pred[b], gold) for a, b in (
                    ("arousal", "arousal_valence"), ("raw", "arousal_valence"),
                    ("raw", "arousal"), ("raw", "valence"))}}
            main = intervals[name]["contrasts"]["arousal_valence minus arousal"]
            print(f"test {name}: arousal_valence − arousal = {main['delta_rmse']:+.4f} "
                  f"[{main['ci95'][0]:+.4f}; {main['ci95'][1]:+.4f}]; selected RMSE 95% "
                  f"[{intervals[name]['selected_rmse_ci95'][0]:.4f}; "
                  f"{intervals[name]['selected_rmse_ci95'][1]:.4f}]", flush=True)
        write_json(self.path / "metrics" / "va_shift_bootstrap.json",
                   {"note": "TEST reviews are resampled. DEV constants are fixed.", "systems": intervals})
        seeds = [name for name, members in selected["systems"].items() if members == [name]]
        summary = {}
        for variant in [*VA_SHIFTS, "selected"]:
            values = [row["RMSE_VA"] for row in records if row["model"] in seeds and row["variant"] == variant]
            summary[variant] = {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)),
                                "n": len(values)}
            print(f"test single models {variant}: {summary[variant]['mean']:.4f} "
                  f"± {summary[variant]['sd']:.4f} (n={len(values)})", flush=True)
        write_json(self.path / "metrics" / "single_seed_summary.json", {RUS[0]: summary})
        return records

    def baseline_predictions(self, dependency, split):
        inputs = load(self.root, RUS, split, labels=False)
        artifact = self.artifact(dependency, f"predictions/baseline/{RUS[0]}/{split}_raw.full.json")
        return predictions_from(artifact, inputs)

    def select_and_train(self, folds):
        model = self.options["models"][0]
        seeds, epochs = self.options["seeds"], self.options["epochs"]
        corpora = tuple(self.options["corpora"])
        if self.stage == 1:
            data = self.dataset(corpora)
            train, val, _ = split_train(data, seeds[0], folds, None)
            if self.options["reference"]:
                from sklearn.model_selection import train_test_split
                val_indices = set()
                for corpus in corpora:
                    indices = [i for i, x in enumerate(data.inputs) if x.corpus == corpus]
                    _, held = train_test_split(indices, test_size=.1, random_state=seeds[0])
                    val_indices.update(held)
                train = data.select([i not in val_indices for i in range(len(data.inputs))])
                val = data.select([i in val_indices for i in range(len(data.inputs))])
            phase2 = train.select([x.corpus == RUS[0] for x in train.inputs]) if self.options["phase2"] else None
            member = self.train("baseline", self.config(model, "regression", seeds[0], epochs), train, val, phase2)
            # Internal validation contains several corpora with possibly colliding IDs.
            from .modeling import load_model, predict
            weights, tokenizer = load_model(member["config"], self.path / member["checkpoint"])
            pred, _ = predict(weights, tokenizer, member["config"], val.inputs, member["metrics"]["fallback"])
            write_json(self.path / "validation_predictions" / "baseline.json",
                       {"prediction": pred.tolist(), "gold": val.labels.tolist()})
            return {"selected_model": model, "epochs": member["metrics"]["epoch"],
                    "reason": "Best internal TRAIN validation epoch"}, {"baseline": [member]}, corpora
        if self.stage in (3, 4):
            return self.cross_validate(folds, model, seeds, epochs)
        choice = self.upstream_selection(4)
        model, corpora = choice["selected_model"], tuple(choice["selected_corpora"])
        epochs = choice["epochs"]
        if self.stage == 5:
            method = "regression"
            if self.dependencies.get("6"):
                gen = self.upstream_selection(6)
                if gen["selected_model"] != model or tuple(gen["selected_corpora"]) != corpora:
                    raise ValueError("Stage 06 used a different backbone or composition")
                method, epochs = gen["selected_method"], gen["epochs"]
            data = self.dataset(corpora)
            if len(seeds) != 6 or len(set(seeds)) != 6:
                raise ValueError("Stage 05 requires exactly six distinct seeds")
            active = self.options.get("active_seeds") or seeds
            if not set(active).issubset(seeds):
                raise ValueError("ACTIVE_SEEDS must be a subset of the six declared seeds")
            members = [self.train(f"seed{seed}", self.config(model, method, seed, epochs), data)
                       for seed in active]
            if set(active) != set(seeds):
                return {"partial": True, "seeds": active}, {}, ()
            members.sort(key=lambda member: seeds.index(member["config"]["seed"]))
            groups = {"ensemble_a": members[:3], "ensemble_b": members[3:]}
            return ({"selected_model": model, "selected_method": method, "selected_corpora": corpora,
                     "epochs": epochs, "reason": "Frozen backbone, data composition and seed sets"},
                    groups, TRANSLATIONS)
        return self.compare_methods(folds, model, corpora, seeds[0])

    def cross_validate(self, folds, model, seeds, epochs):
        candidates = self.options["models"] if self.stage == 3 else ["all", "translated"]
        if self.stage == 4:
            model = self.upstream_selection(3)["selected_model"]
        data_by_candidate = {name: self.dataset(CORPORA if name == "all" else TRANSLATIONS)
                             for name in candidates}
        rows = []
        selected_folds = self.options["folds"]
        grid = definition(self.stage)["options"]
        required_folds = grid.get("folds", list(range(5)))
        required_seeds = grid["seeds"]
        for fold in required_folds:
            budgets = []
            splits = {}
            for name, data in data_by_candidate.items():
                for seed in required_seeds:
                    splits[name, seed] = split_train(data, seed, folds, fold)
                    budgets.append(len(splits[name, seed][0].inputs))
            for name in candidates:
                for seed in required_seeds:
                    label = f"{candidates.index(name)}-fold{fold}-seed{seed}"
                    file = self.path / "cv" / f"{label}.json"
                    chosen = fold in selected_folds and seed in seeds
                    if not file.exists():
                        fetch_optional(self.store, file, f"{self.relative}/cv/{file.name}")
                    if file.exists():
                        rows.append(load_json(file))
                    elif chosen:
                        train, val, outer = splits[name, seed]
                        val = val.select([x.corpus == RUS[0] for x in val.inputs])
                        outer = outer.select([x.corpus == RUS[0] for x in outer.inputs])
                        cfg = self.config(name if self.stage == 3 else model, "regression", seed,
                                          epochs, min(budgets) if self.stage == 4 else None)
                        member = self.train(label, cfg, train, val)
                        path = self.path / "predictions" / "cv" / f"{label}.jsonl"
                        out = self.infer(member, path, outer.inputs)
                        row = {"candidate": name, "fold": fold, "seed": seed,
                               "score": scores(out, outer.labels)["RMSE_VA"], "epoch": member["metrics"]["epoch"]}
                        write_json(file, row)
                        upload_file(self.store, file, f"{self.relative}/cv/{file.name}")
                        rows.append(row)
        write_json(self.path / "cv_results.json", rows)
        if len(rows) < len(candidates) * len(required_folds) * len(required_seeds):
            return {"partial": True, "completed_comparisons": len(rows)}, {}, ()
        if self.stage == 3:
            winner, differences = compare_backbones(rows, candidates)
            model, corpora = winner, TRANSLATIONS
            reason = "Paired CV: lower mean and at least four of five folds"
        else:
            differences = [{"fold": fold, "mean": next(r["score"] for r in rows if
                            r["fold"] == fold and r["candidate"] == "translated") -
                           next(r["score"] for r in rows if r["fold"] == fold and r["candidate"] == "all")}
                           for fold in required_folds]
            winner = "translated" if all(row["mean"] < 0 for row in differences) else "all"
            corpora = TRANSLATIONS if winner == "translated" else CORPORA
            reason = "Exploratory composition screen: translated must win both matched-budget folds"
        selected_epochs = max(1, round(float(np.median([r["epoch"] for r in rows if r["candidate"] == winner]))))
        cfg = self.config(model, "regression", required_seeds[0], selected_epochs)
        member = self.train("selected", cfg, self.dataset(corpora))
        summary = {candidate: {"mean": float(np.mean([r["score"] for r in rows if r["candidate"] == candidate])),
                               "sd": float(np.std([r["score"] for r in rows if r["candidate"] == candidate], ddof=1))}
                   for candidate in candidates}
        return {"selected_model": model, "selected_corpora": corpora,
                "epochs": selected_epochs, "reason": reason, "differences": differences,
                "cv_summary": summary}, {"selected": [member]}, TRANSLATIONS

    def compare_methods(self, folds, model, corpora, seed):
        data = self.dataset(corpora)
        train, val, _ = split_train(data, seed, folds, None)
        groups, choices = {}, {}
        trials = []
        budgets = self.options.get("method_budgets") or definition(6)["options"]["method_budgets"]
        for method in ("regression", "generation"):
            candidates = budgets[method]
            for epochs in candidates:
                trial = self.train(f"{method}-{epochs}", self.config(model, method, seed, epochs) | {"select_last": True},
                                   train, val)
                trials.append({"method": method, "budget": epochs, **trial["metrics"]})
                write_json(self.path / "validation_trials.json", trials)
            best = min((x for x in trials if x["method"] == method),
                       key=lambda x: (x["RMSE_VA"], x["budget"]))
            choices[method] = best
            chosen = best["epoch"]
            groups[method] = [self.train(f"{method}-selected", self.config(model, method, seed, chosen), data)]
        winner = min(choices, key=lambda x: choices[x]["RMSE_VA"])
        return {"selected_model": model, "selected_method": winner, "selected_corpora": corpora,
                "epochs": choices[winner]["epoch"], "reason": "Lowest RMSE among fixed budgets on shared internal TRAIN validation",
                "trials": trials}, groups, TRANSLATIONS

    def test(self, publish=True):
        if self.completed():
            return
        if (self.path / "partial.json").exists():
            print("Частичный запуск: TEST доступен после завершения всех фолдов и сидов.")
            return
        if not (self.path / "selection.json").exists():
            raise FileNotFoundError("Run TRAIN/VAL/DEV preparation before TEST")
        selected = load_json(self.path / "selection.json")
        if selected["identity"] != digest(self.identity):
            raise ValueError("TEST configuration differs from the frozen selection")
        if self.smoke:
            print("Smoke runs omit official TEST.")
            return
        if (self.path / "tested.json").exists():
            if publish:
                self.publish()
            return
        records = []
        if self.stage == 2:
            dep = self.dependency(1)
            raw = self.baseline_predictions(dep, "test")
            variants = dict(self.variants(raw, selected["policies"]["baseline"], RUS[0]))
            for variant, pred in variants.items():
                records.append(self.evaluate("baseline", "test", RUS[0], variant, pred))
            gold = load(self.root, RUS, "test")
            paired = {variant: paired_difference(raw, pred, gold) for variant, pred in variants.items()
                      if variant not in {"raw", "selected"}}
            write_json(self.path / "metrics" / "calibration_paired_bootstrap.json", paired)
        elif self.stage == 7:
            records = self.test_va_shifts(selected)
        else:
            test_sources = {corpus: load(self.root, (corpus,), "test", labels=False)
                            for corpus in selected["corpora"]}
            for members in selected["groups"].values():
                for member in members:
                    self.infer_missing(member, [(self.prediction_path(member, corpus, "test"), inputs)
                                                for corpus, inputs in test_sources.items()])
            for name, members in selected["groups"].items():
                for corpus, inputs in test_sources.items():
                    values = []
                    for member in members:
                        path = self.prediction_path(member, corpus, "test")
                        value = predictions_from(path.with_suffix(".full.json"), inputs)
                        values.append(value)
                        if self.stage == 5:
                            records.append(self.evaluate(member["id"], "test", corpus, "raw", value))
                    raw = np.mean(values, axis=0)
                    for variant, pred in self.variants(raw, selected["policies"][name], corpus):
                        records.append(self.evaluate(name, "test", corpus, variant, pred))
                    if corpus == RUS[0]:
                        gold = load(self.root, RUS, "test")
                        corrected = cal.shift(raw, selected["policies"][name]["bias"])
                        write_json(self.path / "metrics" / f"{name}_paired_bootstrap.json",
                                   {"contrast": "shift minus raw", **paired_difference(raw, corrected, gold)})
        self.store_metrics("test", records)
        if self.stage == 5:
            rus = load(self.root, RUS, "test")
            ensemble = {name: predictions_from(
                self.path / "predictions" / name / RUS[0] / "test_selected.full.json", rus.inputs)
                for name in ("ensemble_a", "ensemble_b")}
            write_json(self.path / "metrics" / "ensemble_reproduction.json",
                       {"contrast": "ensemble_b minus ensemble_a",
                        **paired_difference(ensemble["ensemble_a"], ensemble["ensemble_b"], rus),
                        "official_rmse": {row["model"]: row["RMSE_VA"] for row in records
                                          if row["model"] in ensemble and row["corpus"] == RUS[0]
                                          and row["variant"] == "selected"}})
            write_json(self.path / "metrics" / "single_seed_summary.json", {
                corpus: {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)), "n": len(values)}
                for corpus in selected["corpora"] if (values := [
                    row["RMSE_VA"] for row in records if row["model"].startswith("seed") and row["corpus"] == corpus])
            })
        result = load_json(self.path / "metrics" / "dev.json") + records
        fields = ["model", "split", "corpus", "variant", "RMSE_VA", "RMSE_V", "RMSE_A",
                  "PCC_V", "PCC_A", "bias_V", "bias_A", "n", "evaluation_seconds",
                  "recorded_at", "run_id", "code_revision", "teleai_test_reference", "pai_test_reference"]
        with (self.path / "results.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(result)
        evaluated = ["selection.json", "metrics/dev.json", "metrics/test.json", "results.csv"]
        write_json(self.path / "tested.json",
                   {name: sha256(self.path / name) for name in evaluated})
        if publish:
            self.publish()

    def publish(self, upload=True):
        if self.completed():
            return
        if self.smoke or (self.path / "partial.json").exists():
            return
        tested_file = self.path / "tested.json"
        if not tested_file.is_file():
            raise FileNotFoundError("Run official TEST before publishing.")
        tested = load_json(tested_file)
        if any(sha256(self.path / name) != checksum for name, checksum in tested.items()):
            raise ValueError("Frozen selection or evaluation files changed after TEST.")
        adapters = {}
        selected = load_json(self.path / "selection.json")
        for members in selected.get("groups", {}).values():
            for member in members:
                checkpoint = self.path / member["checkpoint"]
                relative = f"adapter/{member['id']}"
                adapters[member["id"]] = {
                    "path": relative, "checkpoint": member["checkpoint"],
                    "files": inventory(checkpoint), "config": member["config"],
                }
        if not upload or not (self.path / f"{self.run_id}_results.zip").is_file():
            write_json(self.path / "adapters.json", adapters)
            self.record_environment()
            archive = pack_results(self.path, self.remote_root)
            print(f"{archive.name}: {archive.stat().st_size / 1e6:.1f} МБ", flush=True)
        if upload:
            for info in adapters.values():
                upload_bundle(self.store, self.path / info["checkpoint"],
                                               f"{self.relative}/{info['path']}")
            publish_results(self.store, self.path, self.relative)
            print(f"Completed: {self.remote_root}", flush=True)

    def record_environment(self):
        code = self.path / "code"
        code.mkdir(exist_ok=True)
        revision = self.identity["code_revision"]
        paths = ["src/llm_sft", "src/dimabsa", "experiments/01_teleai_baseline/requirements.txt", "AGENTS.md",
                 "research/directions/00_common.md", "research/directions/01_st1_llm_head_calibration.md"]
        for path in (f"experiments/{STAGES[self.stage]}",):
            if subprocess.run(["git", "cat-file", "-e", f"{revision}:{path}"],
                              capture_output=True).returncode == 0:
                paths.append(path)
        paths.append("src/yadisk_store.py")
        tracked_paths = [path for path in paths if git(Path.cwd(), "ls-tree", revision, path)]
        if tracked_paths:
            archive = code / "source.zip"
            subprocess.run(["git", "archive", "--format=zip", "-o", str(archive),
                            revision, "--", *tracked_paths], check=True)
            write_json(code / "version.json", {"commit": revision, "source_sha256": sha256(archive)})
        environment = load_json(self.path / "environment.json")
        (self.path / "environment.txt").write_text(
            "\n".join(sorted({f"{pkg.metadata['Name']}=={pkg.version}"
                              for pkg in importlib.metadata.distributions() if pkg.metadata["Name"]})) + "\n",
            encoding="utf-8")
        hardware = {key: environment[key] for key in ("profile", "gpu", "vram_bytes", "cuda", "precision")
                    if key in environment}
        write_json(self.path / "gpu.json", hardware)
