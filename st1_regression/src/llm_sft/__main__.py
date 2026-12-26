#!/usr/bin/env python3
"""Run a registered experiment stage by stage."""
import argparse
import os
from pathlib import Path
import re

from dimabsa.data import DATA_ROOT
from dimabsa.evaluate import write_json
from yadisk_store import YaDiskStore

from .checkpoint import fetch_optional, load_json, upload_file
from .config import CPU_STAGES, DEFAULTS, PROFILES, STAGES, definition
from .experiment import Experiment, dependency_artifact, load_dependency, preflight
from .hardware import resolve_profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "prepare", "train", "dev", "test", "pack", "archive", "all"))
    parser.add_argument("--stage", type=int, choices=STAGES, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--options", type=Path)
    parser.add_argument("--dependencies", type=Path)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--yadisk-dir", default="nlp-project-DimABSA", choices=["nlp-project-DimABSA"])
    parser.add_argument("--defer-publish", action="store_true")
    parser.add_argument("--storage-checked", action="store_true")
    args = parser.parse_args()
    if "__" in args.run_id or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.run_id):
        parser.error("Invalid run ID")
    stage = definition(args.stage)
    extra = load_json(args.options) if args.options else {}
    defaults = DEFAULTS | stage["options"]
    token = os.environ.pop("YANDEX_DISK_TOKEN", "").strip()
    if not token:
        parser.error("YANDEX_DISK_TOKEN is required: training and publishing store artifacts on Yandex Disk.")
    storage = YaDiskStore(token, args.yadisk_dir)
    profile = resolve_profile(extra.get("profile", defaults["profile"]), args.stage)
    options = defaults | PROFILES[profile] | extra | {"profile": profile}
    dependencies = load_json(args.dependencies) if args.dependencies else stage["dependencies"]
    if args.stage in {3, 4}:
        options["seeds"] = options["seeds"] if options["seeds"] is not None else defaults["seeds"]
        options["folds"] = options["folds"] if options["folds"] is not None else defaults["folds"]
    if options["reference"]:
        if args.stage != 1:
            parser.error("The row-wise reference mode is available for stage 01 only")
        options["aggregate"] = "first"
    if min(options["microbatch"], options["effective_batch"], options["eval_batch"], options["epochs"]) < 1:
        parser.error("Batch sizes and epochs must be positive")
    if args.phase == "preflight":
        print(preflight(args.data, profile, args.stage not in CPU_STAGES and options["device"] == "cuda", args.stage),
              flush=True)
        if not args.storage_checked:
            storage.self_check(need_bytes=0)
        return
    if args.stage not in CPU_STAGES:
        # Persist resolved revisions before training. Resuming cannot silently follow a moving ref.
        local = args.output / STAGES[args.stage] / args.run_id / "model_revisions.json"
        relative = f"{STAGES[args.stage]}/{args.run_id}/model_revisions.json"
        if not local.exists():
            fetch_optional(storage, local, relative)
        revisions = load_json(local) if local.exists() else {}
        requested = options["model_revisions"].copy()
        models = options["models"][:1] if args.stage == 1 else options["models"]
        if args.stage in {4, 5}:
            source = 3 if args.stage == 4 else 4
            dependency = load_dependency(args.output, storage, source, dependencies.get(str(source)))
            selection = load_json(dependency_artifact(storage, dependency, "selection.json"))
            model, revision = selection["selected_model"], selection["selected_revision"]
            if requested.get(model, revision) != revision:
                parser.error(f"{model}: dependency requires revision {revision}")
            requested[model] = revision
            models = [model]
        for model, revision in requested.items():
            if model in revisions and revisions[model] != revision:
                parser.error(f"Model revision changed for existing run: {model}")
            revisions[model] = revision
        from huggingface_hub import HfApi

        for model in models:
            if model not in revisions:
                revisions[model] = HfApi().model_info(model).sha
            if not re.fullmatch(r"[0-9a-f]{40}", revisions[model]):
                parser.error(f"Expected immutable Hugging Face SHA for {model}")
        options["model_revisions"] = revisions
        write_json(local, revisions)
        upload_file(storage, local, relative)
    instance = Experiment(args.stage, args.run_id, options,
                          dependencies, storage, args.output, args.data)
    if args.phase in {"prepare", "all"}:
        instance.prepare()
    if args.phase == "train":
        instance.prepare_training(storage_checked=args.storage_checked)
    if args.phase == "dev":
        instance.prepare_dev()
    if args.phase in {"test", "all"}:
        instance.test(publish=not args.defer_publish)
    if args.phase in {"pack", "archive"}:
        if instance.completed():
            return
        instance.publish(upload=args.phase == "archive")


if __name__ == "__main__":
    main()
