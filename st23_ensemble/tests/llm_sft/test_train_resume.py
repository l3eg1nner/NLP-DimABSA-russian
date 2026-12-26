"""Resumption of training on a tiny Mistral3 (CPU): another physical batch, a break, an incomplete checkpoint."""
import json
import shutil
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
from llm_sft import checkpoint as ckpt
from llm_sft import train as T
from llm_sft.config import RunConfig
from llm_sft.prompting import Example

ROOT = Path(__file__).resolve().parents[2]


def config(**kw):
    base = dict(optim="adamw_torch", backend="hf", epochs=3, lora_r=4, lora_alpha=4, learning_rate=5e-3,
                warmup_steps=2, checkpoint_minutes=1e9, checkpoint_every_steps=0, use_yadisk=False)
    return RunConfig(**{**base, **kw})


def tiny_model(cfg):
    from transformers import Mistral3Config, Mistral3ForConditionalGeneration
    torch.manual_seed(123)
    conf = Mistral3Config(
        text_config=dict(model_type="mistral", vocab_size=97, hidden_size=32, intermediate_size=64, head_dim=8,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2),
        vision_config=dict(model_type="pixtral", hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                           num_attention_heads=2, image_size=28, patch_size=14),
        image_token_index=10)
    model = T.add_lora(Mistral3ForConditionalGeneration(conf).float(), cfg)
    T.check_lora_modules(model)
    return model


@pytest.fixture(scope="module")
def examples():
    rng = np.random.default_rng(0)
    out = []
    for i in range(39):  # 39 = 2 * 16 + 7: the last batch of an epoch is incomplete
        n = int(rng.integers(8, 30))
        out.append(Example(f"s{i}", tuple(rng.integers(12, 97, n).tolist()), int(rng.integers(3, n - 2))))
    return out


def run(cfg, examples, root, physical, model=None, **kw):
    model = model or tiny_model(cfg)
    res = T.train_loop(model, examples, cfg, pad_id=11, physical_batch=physical, device="cpu", ckpt_root=root,
                       identity=cfg.train_identity(), **kw)
    return res, {n: p.detach().clone() for n, p in ckpt.trainable(model).items()}


def with_lora_b(model):
    """As after training: in a new LoRA all B are zero."""
    for n, p in ckpt.trainable(model).items():
        if ".lora_B." in n:
            p.data.fill_(0.01)
    return model


def max_diff(a, b):
    assert a.keys() == b.keys()
    return max(float((a[k] - b[k]).abs().max()) for k in a)


def test_order_covers_each_epoch_once():
    for epoch in range(2):
        seen = [i for s in range(3) for i in T.batch_indices(epoch * 3 + s, 39, 16, 7)]
        assert sorted(seen) == list(range(39))
    assert T.batch_indices(0, 39, 16, 7) != T.batch_indices(3, 39, 16, 7)
    assert T.batch_indices(0, 39, 16, 7) != T.batch_indices(0, 39, 16, 8)


def test_resume_same_batch_is_exact(examples, tmp_path):
    cfg = config()
    full, want = run(cfg, examples, tmp_path / "a", 4)
    run(cfg, examples, tmp_path / "b", 4, stop_after=5)  # middle of the second epoch
    res, got = run(cfg, examples, tmp_path / "b", 4, resume_from=ckpt.fetch_latest(tmp_path / "b", None))
    assert full["step"] == res["step"] == 9
    assert max_diff(want, got) == 0.0
    assert [h["step"] for h in res["history"]] == list(range(1, 10))


def test_resume_with_other_physical_batch(examples, tmp_path):
    """L4 (batch 1) → A100 (batch 4) → L4 (batch 2): the same weights up to rounding."""
    cfg = config()
    start = {n: p.detach().clone() for n, p in ckpt.trainable(tiny_model(cfg)).items()}
    _, want = run(cfg, examples, tmp_path / "a", 8)
    run(cfg, examples, tmp_path / "b", 1, stop_after=2)
    run(cfg, examples, tmp_path / "b", 4, stop_after=7, resume_from=ckpt.fetch_latest(tmp_path / "b", None))
    res, got = run(cfg, examples, tmp_path / "b", 2, resume_from=ckpt.fetch_latest(tmp_path / "b", None))
    assert res["step"] == 9
    moved = max_diff(start, want)
    assert moved > 1e-2 and max_diff(want, got) < 1e-3 * moved


def test_matches_hf_trainer(examples, tmp_path):
    """The same order of examples in transformers.Trainer (batch 4, accumulation 4) gives the same weights."""
    from torch.utils.data import Sampler
    from transformers import Trainer, TrainingArguments
    cfg = config()
    _, ours = run(cfg, examples, tmp_path / "a", 4)
    model = tiny_model(cfg)

    class Order(Sampler):
        epoch = 0

        def __len__(self):
            return len(examples)

        def __iter__(self):
            e, self.epoch = self.epoch, self.epoch + 1
            return iter([i for s in range(3) for i in T.batch_indices(e * 3 + s, len(examples), 16, cfg.seed)])

    order = Order()

    class Ordered(Trainer):
        def _get_train_sampler(self, *a, **k):
            return order

    args = TrainingArguments(output_dir=str(tmp_path / "hf"), per_device_train_batch_size=4,
                             gradient_accumulation_steps=4, num_train_epochs=cfg.epochs, warmup_steps=cfg.warmup_steps,
                             learning_rate=cfg.learning_rate, weight_decay=cfg.weight_decay, optim="adamw_torch",
                             lr_scheduler_type="linear", report_to="none", use_cpu=True, save_strategy="no",
                             logging_steps=1, remove_unused_columns=False, dataloader_pin_memory=False)
    trainer = Ordered(model=model, args=args, train_dataset=examples,
                      data_collator=lambda b: T.collate(b, 11, "cpu"))
    trainer.train()
    assert trainer.state.global_step == 9
    theirs = {n: p.detach() for n, p in ckpt.trainable(model).items()}
    start = {n: p.detach() for n, p in ckpt.trainable(tiny_model(cfg)).items()}
    assert max_diff(ours, theirs) < 1e-3 * max_diff(start, theirs)


def test_oom_halves_physical_batch(examples, tmp_path):
    cfg = config()
    _, want = run(cfg, examples, tmp_path / "a", 4)
    model, calls = tiny_model(cfg), []
    original = model.forward

    def flaky(*a, input_ids=None, **k):
        calls.append(len(input_ids))
        if len(input_ids) > 1 and len(calls) > 6:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return original(*a, input_ids=input_ids, **k)

    model.forward = flaky
    res, got = run(cfg, examples, tmp_path / "b", 4, model=model)
    assert res["physical_batch"] == 1 and res["step"] == 9
    assert max_diff(want, got) < 1e-4


def test_loss_scaling_guard(examples):
    cfg = config()
    model = tiny_model(cfg)
    T.check_loss_scaling(model, examples[0], 11, "cpu", nullcontext)
    original = model.forward
    model.forward = lambda *a, num_items_in_batch=None, **k: original(*a, **k)
    with pytest.raises(RuntimeError, match="num_items_in_batch"):
        T.check_loss_scaling(model, examples[0], 11, "cpu", nullcontext)


# ---------- Loss on dev ----------
def test_mistral_dev_loss_equals_forward_loss(examples):
    """For Mistral the dev loss is computed by other code than the training loss. The numbers must be equal."""
    model = with_lora_b(tiny_model(config()))
    batch = T.collate(examples[:8], 11, "cpu")
    want = float(model(**batch, use_cache=False).loss)
    for physical in (8, 3):
        assert T.mean_loss(model, examples[:8], physical, 11, "cpu", nullcontext) == pytest.approx(want, rel=1e-5)


def test_dev_loss_does_not_change_training(examples, tmp_path):
    cfg = config()
    plain, want = run(cfg, examples, tmp_path / "a", 4)
    res, got = run(cfg, examples, tmp_path / "b", 4, val_examples=examples[:7])
    assert max_diff(want, got) == 0.0 and plain["history"] == res["history"]
    assert plain["val_history"] == [] and [v["step"] for v in res["val_history"]] == [3, 6, 9] and res["steps_per_epoch"] == 3
    assert all(set(v) == {"step", "loss"} and v["loss"] > 0 for v in res["val_history"])
    # RNG and the model mode are the same as before the computation, and it leaves no gradients.
    model = tiny_model(cfg).train()
    before, np_before = torch.get_rng_state(), np.random.get_state()[1].copy()
    head = model.get_base_model().lm_head
    original = head.forward
    head.forward = lambda x: original(x) + 0 * torch.rand(1) + 0 * np.random.rand()  # a layer that consumes random numbers
    T.mean_loss(model, examples[:7], 4, 11, "cpu", nullcontext)
    assert torch.equal(before, torch.get_rng_state()) and (np_before == np.random.get_state()[1]).all()
    assert model.training and all(m.training for m in model.modules()) and all(p.grad is None for p in model.parameters())


def test_dev_losses_survive_resume(examples, tmp_path):
    cfg, val = config(), examples[:7]
    full, _ = run(cfg, examples, tmp_path / "a", 4, val_examples=val)
    run(cfg, examples, tmp_path / "b", 4, val_examples=val, stop_after=6)  # checkpoint exactly at an epoch boundary
    path = ckpt.fetch_latest(tmp_path / "b", None)
    state = json.loads((path / "state.json").read_text(encoding="utf-8"))
    assert state["val_history"] == full["val_history"][:2]
    res, _ = run(cfg, examples, tmp_path / "b", 4, val_examples=val, resume_from=path)
    assert res["val_history"] == full["val_history"]
    del state["val_history"]  # checkpoint of experiment 02
    (path / "state.json").write_text(json.dumps(state), encoding="utf-8")
    res, _ = run(cfg, examples, tmp_path / "c", 4, resume_from=path)
    assert res["step"] == 9 and res["val_history"] == []


def test_failed_dev_loss_does_not_stop_training(examples, tmp_path, monkeypatch, capsys):
    cfg = config()
    _, want = run(cfg, examples, tmp_path / "a", 4)

    def broken(*args):
        raise torch.OutOfMemoryError("CUDA out of memory")
    monkeypatch.setattr(T, "target_loss_sum", broken)
    res, got = run(cfg, examples, tmp_path / "b", 4, val_examples=examples[:3])
    assert res["val_history"] == [] and max_diff(want, got) == 0.0
    assert "dev loss was not computed" in capsys.readouterr().out


def test_other_config_is_rejected(examples, tmp_path):
    cfg = config()
    run(cfg, examples, tmp_path, 4, stop_after=2)
    other = config(seed=1)
    with pytest.raises(RuntimeError, match="seed"):
        run(other, examples, tmp_path, 4, resume_from=ckpt.fetch_latest(tmp_path, None))


def test_resume_from_disk(examples, tmp_path, disk, store):
    """The session broke, there are no local files; the last upload to Yandex Disk is not finished."""
    store.part_bytes = 20000
    cfg = config(checkpoint_every_steps=2)
    _, want = run(cfg, examples, tmp_path / "a", 4)
    res, _ = run(cfg, examples, tmp_path / "b", 4, stop_after=6, store=store)
    assert res["upload_error"] is None
    prefix = "DimABSA/exp/run/checkpoints/"
    assert {f[len(prefix):].split("/")[0] for f in disk.files if f.startswith(prefix)} == {"step-000006"}
    # The checkpoint of step 8 was uploaded without a manifest.
    disk.dirs.add(prefix + "step-000008")
    disk.files[prefix + "step-000008/trainable_safetensors-p000"] = b"half"
    shutil.rmtree(tmp_path / "b")
    path = ckpt.fetch_latest(tmp_path / "b", store)
    assert path.name == "step-000006"
    _, got = run(cfg, examples, tmp_path / "b", 4, resume_from=path, store=store)
    assert max_diff(want, got) == 0.0


def test_failed_upload_keeps_old_checkpoint(examples, tmp_path, disk, store):
    store.part_bytes = 20000
    cfg = config(checkpoint_every_steps=2)
    store.retries = 2
    disk.fail_times("PUT", "step-000004", "507", 99)
    res, _ = run(cfg, examples, tmp_path, 4, stop_after=4, store=store)
    assert "no space left" in res["upload_error"]
    assert store.bundle_manifest("checkpoints/step-000002") is not None
    assert (tmp_path / "step-000004").is_dir()


def test_adapter_is_bf16_and_names_match_vllm_layout(tmp_path):
    from safetensors.torch import load_file
    cfg = config()
    path = T.save_adapter(with_lora_b(tiny_model(cfg)), tmp_path / "adapter", cfg, {"identity": cfg.train_identity()})
    tensors = load_file(str(path / "adapter_model.safetensors"))
    assert len(tensors) == 2 * 7 * 2 and {t.dtype for t in tensors.values()} == {torch.bfloat16}
    assert all(k.startswith("base_model.model.model.language_model.layers.") for k in tensors)
    conf = json.loads((path / "adapter_config.json").read_text())
    assert conf["base_model_name_or_path"] == cfg.model["repo"] and conf["r"] == cfg.lora_r


def test_adamw8bit_state_roundtrip(examples, tmp_path):
    """8-AdamW from bitsandbytes: saving and loading the state. Requires a build that supports CPU."""
    cfg = config(optim="adamw_8bit")
    try:
        _, want = run(cfg, examples, tmp_path / "a", 4)
    except Exception as e:
        pytest.skip(f"AdamW8bit does not work on CPU: {type(e).__name__}: {e}"[:150])
    run(cfg, examples, tmp_path / "b", 4, stop_after=5)
    _, got = run(cfg, examples, tmp_path / "b", 4, resume_from=ckpt.fetch_latest(tmp_path / "b", None))
    assert max_diff(want, got) == 0.0
