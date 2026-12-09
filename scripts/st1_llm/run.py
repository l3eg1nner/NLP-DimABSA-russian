#!/usr/bin/env python3
"""Run the registered experiments from the repository root."""
import argparse
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from st1_llm.protocol import Experiment, STAGES, preflight
from st1_llm.storage import Storage, load_json
from st1_llm.evaluation import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "prepare", "test", "all"))
    parser.add_argument("--stage", type=int, choices=STAGES, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--options", type=Path)
    parser.add_argument("--dependencies", type=Path)
    parser.add_argument("--data", type=Path, default=Path("external/DimABSA2026"))
    parser.add_argument("--output", type=Path, default=Path("outputs/st1_llm"))
    parser.add_argument("--storage", default="local")
    args = parser.parse_args()
    base = Path(__file__).resolve().parents[2] / "configs" / "st1_llm"
    stage = load_json(base / "stages.json")[str(args.stage)]
    extra = load_json(args.options) if args.options else {}
    defaults = load_json(base / "defaults.json") | stage
    profile = extra.get("profile", defaults["profile"])
    options = defaults | load_json(base / "profiles.json")[profile] | extra
    if options["reference"]:
        if args.stage != 1:
            parser.error("The row-wise reference mode is available for stage 01 only")
        options["aggregate"] = "first"
    if "__" in args.run_id or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.run_id):
        parser.error("Invalid run ID")
    if min(options["microbatch"], options["effective_batch"], options["eval_batch"], options["epochs"]) < 1:
        parser.error("Batch sizes and epochs must be positive")
    if args.phase == "preflight":
        print(preflight(args.data, profile, args.stage != 2 and options["device"] == "cuda"))
        Storage(args.storage).preflight()
        return
    if args.stage != 2:
        # Persist resolved revisions before training. Resuming cannot silently follow a moving ref.
        local = args.output / STAGES[args.stage] / args.run_id / "model_revisions.json"
        storage = Storage(args.storage)
        relative = f"{STAGES[args.stage]}/{args.run_id}/model_revisions.json"
        if not local.exists() and not storage.local:
            import subprocess
            try:
                storage.get_file(local, relative)
            except FileNotFoundError:
                pass
            except subprocess.CalledProcessError as error:
                if error.returncode not in {3, 4}:
                    raise
        revisions = load_json(local) if local.exists() else {}
        for model, revision in options["model_revisions"].items():
            if model in revisions and revisions[model] != revision:
                parser.error(f"Model revision changed for existing run: {model}")
            revisions[model] = revision
        from huggingface_hub import HfApi

        for model in options["models"]:
            if model not in revisions:
                revisions[model] = HfApi().model_info(model).sha
            if not re.fullmatch(r"[0-9a-f]{40}", revisions[model]):
                parser.error(f"Expected immutable Hugging Face SHA for {model}")
        options["model_revisions"] = revisions
        write_json(local, revisions)
        storage.put_file(local, relative)
    instance = Experiment(args.stage, args.run_id, options,
                          load_json(args.dependencies) if args.dependencies else {},
                          args.storage, args.output, args.data)
    if args.phase in {"prepare", "all"}:
        instance.prepare()
    if args.phase in {"test", "all"}:
        instance.test()


if __name__ == "__main__":
    main()
