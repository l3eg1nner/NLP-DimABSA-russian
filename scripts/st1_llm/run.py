#!/usr/bin/env python3
"""Run the registered experiments from the repository root."""
import argparse
from pathlib import Path
import re
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from st1_llm.catalog import STAGES, definition
from st1_llm.protocol import Experiment, dependency_artifact, load_dependency, preflight
from st1_llm.hardware import resolve_profile
from st1_llm.storage import Storage, load_json
from st1_llm.evaluation import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "storage-check", "prepare", "train", "dev", "test", "pack", "archive", "all"))
    parser.add_argument("--stage", type=int, choices=STAGES, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--options", type=Path)
    parser.add_argument("--dependencies", type=Path)
    parser.add_argument("--data", type=Path, default=Path("external/DimABSA2026"))
    parser.add_argument("--output", type=Path, default=Path("outputs/st1_llm"))
    parser.add_argument("--storage", default="local")
    parser.add_argument("--session-logs", type=Path)
    parser.add_argument("--defer-publish", action="store_true")
    parser.add_argument("--storage-checked", action="store_true")
    args = parser.parse_args()
    if "__" in args.run_id or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.run_id):
        parser.error("Invalid run ID")
    if args.session_logs and not re.fullmatch(r"[a-zA-Z0-9._-]+", args.session_logs.name):
        parser.error("Invalid session log directory")
    base = Path(__file__).resolve().parents[2] / "configs" / "st1_llm"
    stage = definition(args.stage)
    extra = load_json(args.options) if args.options else {}
    defaults = load_json(base / "defaults.json") | stage["options"]
    storage = Storage(args.storage)
    if args.phase == "storage-check":
        storage.preflight()
        return
    profile = resolve_profile(extra.get("profile", defaults["profile"]), args.stage)
    options = defaults | load_json(base / "profiles.json")[profile] | extra | {"profile": profile}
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
        print(preflight(args.data, profile, args.stage != 2 and options["device"] == "cuda", args.stage),
              flush=True)
        if not args.storage_checked:
            storage.preflight()
        return
    if args.stage != 2:
        # Persist resolved revisions before training. Resuming cannot silently follow a moving ref.
        local = args.output / STAGES[args.stage] / args.run_id / "model_revisions.json"
        relative = f"{STAGES[args.stage]}/{args.run_id}/model_revisions.json"
        if not local.exists():
            storage.get_optional(local, relative)
        revisions = load_json(local) if local.exists() else {}
        requested = options["model_revisions"].copy()
        models = options["models"][:1] if args.stage == 1 else options["models"]
        if args.stage in {4, 5, 6}:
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
        storage.put_file(local, relative)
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
        if args.session_logs:
            folder = instance.path / "logs" / args.session_logs.name
            folder.mkdir(parents=True, exist_ok=True)
            for log in args.session_logs.glob("*.log"):
                if log.name.startswith(("train_", "dev_", "test_", "prepare_")):
                    shutil.copy2(log, folder / log.name)
        instance.publish(upload=args.phase == "archive")


if __name__ == "__main__":
    main()
