from pathlib import Path

import nbformat
import numpy as np
import pytest
import torch

from dimabsa.shift import fit_linear, fit_shift, linear, shift, sinkhorn
from dimabsa.data import CORPORA, OUTLIER, TRANSLATIONS, Dataset, Example, audit, fold_manifest, load, split_train
from dimabsa.evaluate import official, scores, write_predictions
from llm_sft.modeling import Batches, load_model, parse_generation, predict, prompt, regression_loss
from llm_sft.experiment import compare_backbones, predictions_from
from directory_disk import DirectoryDisk
from llm_sft.checkpoint import load_json
from llm_sft.train import batch_windows, train_run

DATA = Path("external/DimABSA2026")
torch.set_num_threads(1)


def test_pinned_data_and_folds():
    assert DATA.is_dir(), "Run the documented pinned dataset setup"
    manifest = fold_manifest(DATA)
    assert len(manifest) == 1239
    assert OUTLIER not in manifest
    prepared = load(DATA, TRANSLATIONS, "train")
    assert len([x for x in prepared.inputs if x.corpus == TRANSLATIONS[0]]) == 1960
    assert all(x.id != OUTLIER for x in prepared.inputs)
    mixed = load(DATA, CORPORA, "train")
    for fold in range(5):
        sets = split_train(prepared, 42, manifest, fold)
        groups = [{x.group for x in s.inputs} for s in sets]
        assert not any(a & b for i, a in enumerate(groups) for b in groups[i + 1:])
        assert all(manifest[x.id] == fold for x in sets[2].inputs)
        mixed_inner = split_train(mixed, 42, manifest, fold)[1]
        assert {x.key for x in mixed_inner.inputs if x.corpus in TRANSLATIONS} == {
            x.key for x in sets[1].inputs}
    assert audit(DATA)["overlap"]["train/test"]["ids"] == 0


def test_gold_and_perturbed_dev(tmp_path):
    dev = load(DATA, TRANSLATIONS[:1], "dev")
    test_inputs = load(DATA, TRANSLATIONS[:1], "test", labels=False)
    assert "VA" not in vars(test_inputs[0])
    assert len(dev.inputs) == 81
    assert len(load(DATA, TRANSLATIONS[:1], "dev2").inputs) == 84
    path = tmp_path / "pred.jsonl"
    gold = DATA / "task-dataset/track_a/subtask_1/rus/rus_restaurant_dev_task1.jsonl"
    for bias in [0., .2345]:
        values = shift(dev.labels, bias)
        write_predictions(path, dev.inputs, values)
        got = official(DATA, path, gold, tmp_path / "evaluator.log")
        assert got["RMSE_VA"] == pytest.approx(scores(values.round(2), dev.labels)["RMSE_VA"])
    assert got["RMSE_VA"] > 0
    with pytest.raises(ValueError):
        write_predictions(path, [dev.inputs[0]] * 2, dev.labels[:2])


def test_calibrations_and_key_alignment(tmp_path):
    gold = np.array([[2., 2.], [3., 4.], [4., 5.], [5., 6.]])
    predictions = gold + [0, .7]
    summary = fit_shift(predictions, gold, ["r1", "r1", "r2", "r3"])
    assert summary["apply"] and summary["bias"] == pytest.approx(.7)
    assert shift(predictions, summary["bias"]) == pytest.approx(gold)
    both = gold + [.4, .7]
    valence = fit_shift(both, gold, ["r1", "r1", "r2", "r3"], axis=0)
    assert valence["apply"] and valence["bias"] == pytest.approx(.4)
    assert shift(both, .7, valence["bias"]) == pytest.approx(gold)
    assert shift(both, 0., 9.)[:, 0] == pytest.approx(np.ones(4))
    assert linear(predictions, fit_linear(predictions, gold)) == pytest.approx(gold)
    assert sinkhorn(predictions, gold).mean(0) == pytest.approx(gold.mean(0), abs=1e-7)
    path = tmp_path / "pred.jsonl"
    a, b = [Example(TRANSLATIONS[0], k, "aspect", "text") for k in ("a", "b")]
    write_predictions(path, [b, a], [[2., 4.], [3., 5.]])
    saved = path.with_suffix(".full.json")
    assert predictions_from(saved, [a, b]) == pytest.approx(np.array([[3., 5.], [2., 4.]]))
    with pytest.raises(ValueError):
        predictions_from(saved, [a])
    assert scores(np.ones((4, 2)), gold)["PCC_A"] is None


def test_windows_parser_and_qualification():
    assert [[len(x) for x in w] for w in batch_windows(list(range(11)), 8, 3)] == [[3, 3, 2], [3]]
    assert parse_generation(" 3.25#6 ") == (3.25, 6)
    for answer in ["3.25#10", "nan#2", "3,2#4.1", "2#2 plus more", ""]:
        assert parse_generation(answer) is None
    rows = [{"candidate": model, "fold": fold, "seed": seed,
             "score": (1.2 if fold == 0 else .8) if model == "new" else 1.}
            for fold in range(5) for seed in [42, 43] for model in ["base", "new"]]
    assert compare_backbones(rows, ["base", "new"])[0] == "new"
    for row in rows:
        if row["candidate"] == "new" and row["fold"] == 1:
            row["score"] = 1.1
    assert compare_backbones(rows, ["base", "new"])[0] == "base"


@pytest.fixture
def tiny(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    path = tmp_path / "tiny"
    vocab = {token: i for i, token in enumerate(
        ["[PAD]", "[UNK]", "[EOS]", "text", "aspect", "[", "]", "ASPECT", "TEXT",
         "/", "5", "00", ".", "#", "4", "6", "7"])}
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]",
                                       eos_token="[EOS]", unk_token="[UNK]")
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(vocab), hidden_size=16,
                                        intermediate_size=32, num_hidden_layers=1,
                                        num_attention_heads=2, num_key_value_heads=1,
                                        max_position_embeddings=128, pad_token_id=0, eos_token_id=2))
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    inputs = [Example(TRANSLATIONS[0], f"{i}:1", "aspect", "text " * (1 + i)) for i in range(8)]
    labels = np.array([[4 + i % 3, 5 + i % 2] for i in range(8)], dtype=float)
    data = Dataset(inputs, labels)
    config = {"model": str(path), "model_revision": "a" * 40, "method": "regression",
              "profile": "cpu", "device": "cpu", "max_length": 128, "checkpointing": True,
              "rdrop": True, "pgd": True, "seed": 42, "epochs": 2, "eval_batch": 4,
              "microbatch": 2, "effective_batch": 4}
    return data, config


def test_tiny_lora_losses_and_generation(tiny):
    data, config = tiny
    model, tokenizer = load_model(config)
    batch = Batches(tokenizer, config)(data.inputs[:3])
    model.train()
    first, second = model(**batch), model(**batch)
    assert not torch.equal(first, second)
    loss = regression_loss(model, batch, torch.tensor(data.labels[:3], dtype=torch.float32), config)
    loss.backward()
    assert torch.all((1 <= first) & (first <= 9))
    assert model.head.weight.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in model.named_parameters()
               if "lora_B" in n)
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
    model.eval()
    with torch.no_grad():
        assert torch.allclose(model(**batch)[0], model(**Batches(tokenizer, config)(data.inputs[:1]))[0],
                              atol=1e-6)
    assert "Opinion" not in prompt(data.inputs[0])

    generation = config | {"method": "generation", "rdrop": False, "pgd": False, "epochs": 1}
    generator, tokenizer = load_model(generation)
    collate = Batches(tokenizer, generation)
    batch = collate(data.inputs[:3], data.labels[:3])
    for mask, label in zip(batch["attention_mask"], batch["labels"], strict=True):
        assert (label[~mask.bool()] == -100).all()
        active = label[label != -100]
        assert 1 < len(active) <= 20
        assert active[-1] == tokenizer.eos_token_id
    assert "labels" not in collate(data.inputs[:3])
    out, invalid = predict(generator, tokenizer, generation, data.inputs[:3], [5., 6.])
    assert out.shape == (3, 2) and 0 <= invalid <= 3


def test_resume_with_partial_window_and_verified_storage(tiny, tmp_path, monkeypatch):
    data, config = tiny
    train, val = (data.select([i < 5 for i in range(8)]), data.select([i >= 5 for i in range(8)]))
    destination = tmp_path / "persistent"
    storage = DirectoryDisk(destination)
    first_upload = storage.upload_bundle

    def fail_second_checkpoint(path, relative):
        if relative.endswith("step-000004"):
            raise OSError("test interruption")
        return first_upload(path, relative)

    monkeypatch.setattr(storage, "upload_bundle", fail_second_checkpoint)
    with pytest.raises(OSError, match="test interruption"):
        train_run(tmp_path / "original", "resume-test", storage, config, train, val)
    monkeypatch.setattr(storage, "upload_bundle", first_upload)
    resumed_path, metrics = train_run(tmp_path / "new_runtime", "resume-test", storage, config, train, val)
    clean_path, expected = train_run(tmp_path / "clean", "clean", None, config, train, val)
    assert metrics["RMSE_VA"] == pytest.approx(expected["RMSE_VA"], abs=1e-9)
    assert load_json(resumed_path.parent / "history.json")[-1]["global_step"] == 4
    resumed_model, tokenizer = load_model(config, resumed_path)
    clean_model, clean_tokenizer = load_model(config, clean_path)
    actual, _ = predict(resumed_model, tokenizer, config, val.inputs, [5, 5])
    expected, _ = predict(clean_model, clean_tokenizer, config, val.inputs, [5, 5])
    assert actual == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("file", sorted(Path("experiments").glob("*/notebook.ipynb")))
def test_notebook_schema_and_python(file):
    notebook = nbformat.read(file, as_version=4)
    nbformat.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            compile(cell.source, str(file), "exec")
            assert cell.outputs == []
    code = "\n".join(cell.source for cell in notebook.cells if cell.cell_type == "code")
    assert ("runner.run_all" in code or
            ("runner.train" in code and '"dev"' in code and '"test"' in code and "runner.save_results" in code))
    assert "YANDEX_DISK_TOKEN" in code and "RCLONE_CONFIG" not in code


@pytest.fixture
def synthetic_workflow(tiny, tmp_path, monkeypatch):
    import json
    import shutil

    from llm_sft import experiment as protocol

    _, config = tiny
    fake_root = tmp_path / "synthetic_data"
    evaluator = fake_root / "evaluation_script" / "metrics_subtask_1_2_3.py"
    evaluator.parent.mkdir(parents=True)
    shutil.copyfile(DATA / "evaluation_script" / evaluator.name, evaluator)

    for corpus in CORPORA:
        for split, suffix, task, offset, n in (
            ("train", "train_task1", 1, 100, 25), ("dev", "dev_task1", 1, 200, 8),
            ("dev2", "dev_task2", 2, 300, 8), ("test", "test_task1", 1, 400, 8),
        ):
            target = fake_root / "task-dataset" / "track_a" / f"subtask_{task}" / corpus.split("_")[0]
            target.mkdir(parents=True, exist_ok=True)
            with (target / f"{corpus}_{suffix}.jsonl").open("w") as stream:
                for j in range(n):
                    item = {"Aspect": "aspect", "VA": f"{4 + j % 3}#{5 + j % 2}"}
                    if task == 2:
                        item["Opinion"] = "unused opinion"
                    row = {"ID": f"{offset + j}:1", "Text": f"text {offset + j}",
                           "Aspect_VA" if task == 1 else "Triplet": [item]}
                    stream.write(json.dumps(row) + "\n")

    # Fixture copies the real evaluator but carries intentionally synthetic JSONL.
    monkeypatch.setattr(protocol, "check_dataset", lambda _: None)
    output = tmp_path / "output"
    options = config | {"model_revisions": {config["model"]: config["model_revision"]},
                       "models": [config["model"]], "corpora": [TRANSLATIONS[0]],
                       "reference": False, "aggregate": "mean", "phase2": False,
                       "mode": "full", "resume": True, "seeds": [42], "rdrop": False,
                       "pgd": False, "epochs": 1}
    return protocol, options, output, fake_root


def test_full_baseline_and_calibration_on_synthetic_data(synthetic_workflow):
    protocol, options, output, fake_root = synthetic_workflow
    storage = DirectoryDisk(output.parent / "persistent")
    baseline = protocol.Experiment(1, "tiny-baseline", options, {}, storage, output, fake_root)
    baseline.prepare_training()
    assert not (baseline.path / "selection.json").exists()
    baseline.prepare_dev()
    assert (baseline.path / "selection.json").exists()
    assert not (baseline.path / "metrics" / "test.json").exists()
    baseline.test(publish=False)
    assert not baseline.completed()
    assert (baseline.path / "tested.json").is_file()
    baseline.publish(upload=False)
    assert not baseline.completed()
    assert (baseline.path / "tiny-baseline_results.zip").is_file()
    baseline.publish()
    assert baseline.completed()
    adapter = storage.path / baseline.relative / "adapter"
    assert list(adapter.glob("**/adapter_model.safetensors"))
    import zipfile
    with zipfile.ZipFile(baseline.path / "tiny-baseline_results.zip") as archive:
        names = [name.split("/", 1)[1] for name in archive.namelist()]
        assert "code/source.zip" in names and "environment.txt" in names and "gpu.json" in names
        assert any(name.endswith("test_raw.jsonl") for name in names)
        assert not any(name.endswith((".pt", ".safetensors", ".full.json")) for name in names)
    fresh = output.parent / "fresh-session"
    reopened = protocol.Experiment(1, "tiny-baseline", options, {}, storage, fresh, fake_root)
    reopened.prepare()
    reopened.test()
    assert reopened.completed()
    assert (reopened.path / "tiny-baseline_results.zip").read_bytes() == (baseline.path / "tiny-baseline_results.zip").read_bytes()
    assert not (reopened.path / "runs").exists()
    stage2 = protocol.Experiment(2, "tiny-calibration", options, {"1": "tiny-baseline"},
                                 storage, output.parent / "calibration-session", fake_root)
    stage2.prepare()
    assert not (stage2.path / "metrics" / "test.json").exists()
    stage2.test()
    results = load_json(stage2.path / "metrics" / "test.json")
    assert {row["variant"] for row in results} == {"raw", "shift", "linear", "sinkhorn", "selected"}
    assert stage2.completed()


def test_cv_composition_ensemble_and_generation_on_synthetic_data(synthetic_workflow, tmp_path, monkeypatch):
    import shutil

    protocol, options, output, fake_root = synthetic_workflow
    import dimabsa.evaluate as evaluation

    def fast_official(root, predictions, gold, log):
        # The baseline/calibration integration test exercises the subprocess.
        from dimabsa.data import jsonl

        labels = [tuple(map(float, item["VA"].split("#"))) for row in jsonl(gold) for item in row["Aspect_VA"]]
        values = [tuple(map(float, item["VA"].split("#"))) for row in jsonl(predictions)
                  for item in row["Aspect_VA"]]
        return evaluation.scores(values, labels)

    monkeypatch.setattr(protocol, "official", fast_official)
    alternate = tmp_path / "tiny_alternate"
    shutil.copytree(options["model"], alternate)
    options |= {"models": [options["model"], str(alternate)],
                "model_revisions": options["model_revisions"] | {str(alternate): "b" * 40},
                "seeds": [42, 43], "folds": list(range(5))}
    partial = protocol.Experiment(3, "tiny-cv", options | {"seeds": [42], "folds": [0]},
                                  {}, None, output, fake_root)
    partial.prepare()
    partial.test()
    assert not (partial.path / "selection.json").exists()
    assert len(load_json(partial.path / "cv_results.json")) == 2

    cv = protocol.Experiment(3, "tiny-cv", options, {}, None, output, fake_root)
    cv.prepare()
    assert len(load_json(cv.path / "cv_results.json")) == 20
    cv.test()
    assert cv.completed()

    composition = protocol.Experiment(4, "tiny-composition", options, {"3": "tiny-cv"},
                                       None, output, fake_root)
    composition.prepare()
    assert len(load_json(composition.path / "cv_results.json")) == 4
    composition.test()
    assert composition.completed()

    ensemble = protocol.Experiment(5, "tiny-ensemble", options | {"seeds": list(range(42, 48))},
                                    {"4": "tiny-composition"}, None, output, fake_root)
    ensemble.prepare()
    selection = load_json(ensemble.path / "selection.json")
    assert set(selection["groups"]) == {"ensemble_a", "ensemble_b"}
    assert all(len(members) == 3 for members in selection["groups"].values())
    ensemble.test()
    assert load_json(ensemble.path / "metrics" / "single_seed_summary.json")[TRANSLATIONS[0]]["n"] == 6

    shifts = protocol.Experiment(7, "tiny-shifts", options, {"5": "tiny-ensemble"}, None, output, fake_root)
    shifts.prepare()
    assert not (shifts.path / "metrics" / "test.json").exists()
    frozen = load_json(shifts.path / "selection.json")
    assert list(frozen["systems"]) == [f"seed{seed}" for seed in range(42, 48)] + ["ensemble_a", "ensemble_b"]
    shifts.test()
    assert shifts.completed()
    rows = {(row["model"], row["variant"]): row for row in load_json(shifts.path / "metrics" / "test.json")}
    assert len(rows) == 8 * 5
    before = {(row["model"], row["variant"]): row for row in load_json(ensemble.path / "metrics" / "test.json")
              if row["corpus"] == TRANSLATIONS[0]}
    for name in ("ensemble_a", "ensemble_b"):
        assert rows[name, "raw"]["RMSE_VA"] == pytest.approx(before[name, "raw"]["RMSE_VA"], abs=1e-9)
        assert rows[name, "arousal"]["RMSE_VA"] == pytest.approx(before[name, "shift"]["RMSE_VA"], abs=1e-9)
    for name, policy in frozen["policies"].items():
        raw, both = rows[name, "raw"]["full_precision"], rows[name, "arousal_valence"]["full_precision"]
        for axis, dimension in (("V", "valence"), ("A", "arousal")):
            assert both[f"bias_{axis}"] == pytest.approx(raw[f"bias_{axis}"] - policy[dimension]["bias"], abs=1e-9)
        assert policy["selected"] == [d for d in ("arousal", "valence") if policy[d]["apply"]]

    methods = protocol.Experiment(6, "tiny-methods", options, {"4": "tiny-composition"},
                                   None, output, fake_root)
    methods.prepare()
    selection = load_json(methods.path / "selection.json")
    assert {(trial["method"], trial["budget"]) for trial in selection["trials"]} == {
        ("regression", 5), ("regression", 10), ("generation", 1), ("generation", 3)}
    assert selection["selected_method"] == min(selection["trials"], key=lambda trial: trial["RMSE_VA"])["method"]
    assert not (methods.path / "metrics" / "test.json").exists()
    methods.test()
    assert methods.completed()


def test_resume_inside_epoch_preserves_training(tiny, tmp_path, monkeypatch):
    data, config = tiny
    train, val = (data.select([i < 5 for i in range(8)]), data.select([i >= 5 for i in range(8)]))
    config |= {"epochs": 1, "checkpoint_interval_seconds": 0}
    persistent = tmp_path / "persistent"
    storage = DirectoryDisk(persistent)
    upload = storage.upload_bundle

    def interrupt_before_epoch_end(path, relative):
        if relative.endswith("step-000002"):
            raise OSError("interrupted during upload")
        return upload(path, relative)

    monkeypatch.setattr(storage, "upload_bundle", interrupt_before_epoch_end)
    with pytest.raises(OSError, match="interrupted"):
        train_run(tmp_path / "first", "run", storage, config, train, val)
    # Checkpoints before the end of training stay local. Disk receives only the final one.
    assert not (persistent / "run").exists()
    pointer = load_json(tmp_path / "first/latest.json")
    assert (pointer["epoch"], pointer["window"]) == (0, 1)
    assert not (tmp_path / "first/checkpoints/step-000001/best").exists()
    monkeypatch.setattr(storage, "upload_bundle", upload)
    resumed_path, metrics = train_run(tmp_path / "first", "run", storage, config, train, val)
    assert load_json(persistent / "run/latest.json")["checkpoint"] == "step-000002"
    assert [p.name for p in (persistent / "run").iterdir() if p.is_dir()] == ["step-000002"]
    clean_path, expected = train_run(tmp_path / "clean", "clean", None, config, train, val)
    assert metrics["RMSE_VA"] == pytest.approx(expected["RMSE_VA"], abs=1e-9)
    assert metrics["loss"] == pytest.approx(expected["loss"], abs=1e-9)
    assert metrics["global_step"] == expected["global_step"] == 2
    resumed_model, tokenizer = load_model(config, resumed_path)
    clean_model, clean_tokenizer = load_model(config, clean_path)
    actual, _ = predict(resumed_model, tokenizer, config, val.inputs, [5, 5])
    expected, _ = predict(clean_model, clean_tokenizer, config, val.inputs, [5, 5])
    assert actual == pytest.approx(expected, abs=1e-9)
