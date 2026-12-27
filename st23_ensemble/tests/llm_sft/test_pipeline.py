"""The whole path of the notebook on CPU: a tiny model instead of Mistral-24B or Gemma-27B, fake vLLM and Yandex Disk."""
import json
import sys
import zipfile
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("scipy")
from fake_yadisk import TOKEN
from llm_sft import checkpoint as ckpt
from llm_sft import finalize, generate, runner
from llm_sft import train as T
from llm_sft.config import RunConfig, select_profile
from llm_sft.data import eval_records
from llm_sft.prompting import label_text
from test_gemma import tiny_gemma_base

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(params=["experiment 02", "experiment 03, gemma", "experiment 05, gemma st3"])
def cfg(request, tmp_path, official):
    from huggingface_hub import snapshot_download
    kw = {"experiment 02": {},
          "experiment 03, gemma": dict(experiment="03_train_only_st2", model_key="gemma-3-27b", data_mode="train_only",
                                       eval_splits=["dev", "test"], gen_seed=200),
          "experiment 05, gemma st3": dict(experiment="05_st3_train_only", model_key="gemma-3-27b", subtask=3, data_mode="train_only",
                                           eval_splits=["dev", "test"], gen_seed=400, max_model_len=1280, smoke_longest=True),
          }[request.param]
    cfg = RunConfig(**kw, smoke_test=True, optim="adamw_torch", backend="hf", lora_r=4, external_dir=str(ROOT.parent / "external"),
                    work_dir=str(tmp_path / "runs"), models_dir=str(tmp_path / "models"), smoke_train_examples=20)
    try:
        snapshot_download(cfg.model["repo"], revision=cfg.model["revision"], local_dir=cfg.base_model_dir,
                          allow_patterns=["tokenizer*", "special_tokens_map.json"])
    except Exception as e:
        pytest.skip(f"Tokenizer not downloaded: {type(e).__name__}")
    return cfg


def tiny_base(path):
    from transformers import Mistral3Config, Mistral3ForConditionalGeneration
    torch.manual_seed(0)
    return Mistral3ForConditionalGeneration(Mistral3Config(
        text_config=dict(model_type="mistral", vocab_size=1000, hidden_size=8, intermediate_size=16, head_dim=4,
                         num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1),
        vision_config=dict(model_type="pixtral", hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                           num_attention_heads=2, image_size=28, patch_size=14))).float()


def small_vocab(collate):
    """Token ids modulo 1000: logits over the full Mistral vocabulary do not fit the memory of a laptop."""
    def wrapped(*args):
        batch = collate(*args)
        batch["input_ids"] %= 1000
        batch["labels"] = torch.where(batch["labels"] >= 0, batch["labels"] % 1000, batch["labels"])
        return batch
    return wrapped


def test_smoke_path(cfg, store, disk, monkeypatch, capsys):
    store.part_bytes = 10 ** 6
    gemma = cfg.model["family"] == "gemma"
    profile = select_profile("NVIDIA A100-SXM4-40GB", 40.0, cfg)
    monkeypatch.setattr(T, "DEVICE", "cpu")
    monkeypatch.setattr(T, "collate", small_vocab(T.collate))
    monkeypatch.setattr(T, "load_hf_base", (lambda path: tiny_gemma_base(1000, 8)) if gemma else tiny_base)
    monkeypatch.setattr(T, "current_profile", lambda c: profile)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda **k: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: "NVIDIA A100")
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 0)
    monkeypatch.setattr(ckpt, "store_from_env", lambda c, log: store)
    monkeypatch.setattr(generate, "store_from_env", lambda c, log: store)
    texts = {r["ID"]: label_text(r, cfg.subtask) for split in cfg.eval_splits for r in eval_records(cfg, split)}
    engines = []

    def fake_vllm(c, adapter):
        engines.append(adapter)
        return (lambda chunk: [{"id": i, "sample": k, "seed": s, "text": texts[i], "finish_reason": "stop",
                                "stop_reason": None, "n_tokens": 1} for i, k, s, _ in chunk],
                lambda ids, use_adapter: ([5], [{5: -0.5 if use_adapter else -1.0}], "x"))
    monkeypatch.setattr(generate, "make_vllm_generate", fake_vllm)
    stages = {"llm_sft.train": T.main, "llm_sft.generate": generate.main, "llm_sft.finalize": finalize.main}
    ran = []

    def in_process(python, src, module, c, args=(), token=None, store=None):
        c.save(c.run_dir / "config.json")
        ran.append((module, args))
        stages[module]([str(c.run_dir / "config.json"), *map(str, args)])
    monkeypatch.setattr(runner, "run_stage", in_process)

    runner.train("py", "src", cfg, TOKEN, store)
    out = capsys.readouterr().out
    assert "Stopped at step 2" in out and "Downloading checkpoints/step-000002" in out
    assert "Resuming from step 2 of 4, physical batch 4" in out and "Adapter uploaded" in out
    assert not [f for f in disk.files if "/checkpoints/" in f]
    assert [f for f in disk.files if "/adapter/" in f]
    meta = json.loads((cfg.run_dir / "adapter" / "train_meta.json").read_text(encoding="utf-8"))
    assert meta["steps_per_epoch"] == 2 and len(meta["history"]) == 4
    # The smoke test on the longest examples runs only where it is enabled (notebook 05).
    assert ("longest train" in out) is cfg.smoke_longest
    assert meta["identity"].get("smoke_longest", False) is cfg.smoke_longest and "peak GPU memory 0.0 GiB (reserved 0.0 GiB)" in out
    # The dev loss exists only if dev is not used for training; the number after the first epoch comes from the checkpoint.
    assert [v["step"] for v in meta["val_history"]] == ([2, 4] if gemma else []) and ("mean dev loss" in out) == gemma
    T.main([str(cfg.run_dir / "config.json")])
    assert "Training is already finished" in capsys.readouterr().out

    monkeypatch.setattr(generate, "make_vllm_generate", lambda c, a: (
        lambda chunk: pytest.fail("generation without an active adapter"), lambda ids, use: ([5], [{5: -1.0}], "x")))
    with pytest.raises(RuntimeError, match="adapter is not active"):  # vLLM answers as the base model
        runner.run_stage("py", "src", "llm_sft.generate", cfg)
    monkeypatch.setattr(generate, "make_vllm_generate", fake_vllm)
    runner.run_stage("py", "src", "llm_sft.generate", cfg)
    runner.run_stage("py", "src", "llm_sft.generate", cfg)  # the repeat does not start vLLM
    assert len(engines) == 1
    runner.run_stage("py", "src", "llm_sft.finalize", cfg)
    m = runner.show_metrics(cfg)
    assert m["splits"]["test"]["official"]["cF1"] == pytest.approx(1.0) and m["splits"]["test"]["sentences"] == 8
    assert list(m["splits"]) == cfg.eval_splits
    (cfg.run_dir / "logs").mkdir()
    for name in ("environment.txt", "gpu.txt"):
        (cfg.run_dir / name).write_text("x")
    archive = runner.save_results(cfg, store, lambda path: None)
    assert disk.files[f"DimABSA/exp/run/{archive.name}"] == archive.read_bytes()
    names = {Path(n).name for n in zipfile.ZipFile(archive).namelist()}
    assert {"adapter_check.json", "metrics.json", "train_meta.json", "config.json", "environment.txt"} <= names
    assert {f"{kind}_{split}.jsonl" for kind in ("predictions", "raw_answers", "parsed_answers") for split in cfg.eval_splits} <= names
    out = capsys.readouterr().out
    assert "adapter: present" in out and "MISSING" not in out
    assert not any(TOKEN.encode() in data for data in disk.files.values())


@pytest.mark.usefixtures("linux")
def test_run_stage_hides_token_and_reports_errors(tmp_path, store, disk, capsys):
    (tmp_path / "stage_mod.py").write_text(
        "import os, sys\nt = os.environ['YANDEX_DISK_TOKEN']\nprint('token', t)\nraise RuntimeError('CUDA out of memory ' + t)\n")
    cfg = RunConfig(work_dir=str(tmp_path / "runs"))
    with pytest.raises(RuntimeError, match="GPU memory") as e:
        runner.run_stage(sys.executable, tmp_path, "stage_mod", cfg, token=TOKEN, store=store)
    assert TOKEN not in capsys.readouterr().out + str(e.value)
    log = [v for k, v in disk.files.items() if "/logs/stage_mod_" in k]
    assert log and "token ***" in log[0].decode() and TOKEN.encode() not in log[0]
    assert TOKEN not in (cfg.run_dir / "config.json").read_text()


def test_reset_only_for_smoke(store):
    with pytest.raises(RuntimeError, match="smoke test"):
        runner.reset_smoke(RunConfig(), store)
