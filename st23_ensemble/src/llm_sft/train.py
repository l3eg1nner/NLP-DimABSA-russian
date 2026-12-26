"""LoRA training that can resume after a break.

A custom loop instead of SFTTrainer: on resume Trainer takes the physical batch from the checkpoint, and on another GPU
the effective batch would no longer be 16. Here everything is derived from the optimizer step number. The arithmetic of a step is the same,
as in Trainer (covered by a test): the summed loss is divided by the number of target tokens in the whole effective batch,
clip 1.0, AdamW, linear decay after warmup.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import os
import random
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import checkpoint as ckpt
from .adapter_store import fetch_adapter, publish_or_warn
from .config import CODE_VERSION, RunConfig, current_profile, digest

DEVICE = "cuda"
LORA_LEAVES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
# Names that vLLM 0.14.1 maps to its own for Mistral3 and Gemma3 (hf_to_vllm_mapper: model.language_model. ->
# language_model.model.). Weights with other names are silently not applied.
ADAPTER_KEY = re.compile(r"base_model\.model\.model\.language_model\.layers\.(\d+)\.(?:self_attn|mlp)\."
                         rf"({'|'.join(LORA_LEAVES)})\.lora_([AB])\.weight")


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


# ---------- Order of examples and a step ----------
def steps_per_epoch(n: int, effective_batch: int) -> int:
    return math.ceil(n / effective_batch)  # the last incomplete batch is also a step, as in Trainer


def batch_indices(step: int, n: int, effective_batch: int, seed: int) -> list[int]:
    """Examples of step `step` (from zero). Depends only on the seed and the step number."""
    epoch, pos = divmod(step, steps_per_epoch(n, effective_batch))
    order = np.random.default_rng([seed, epoch]).permutation(n)
    return order[pos * effective_batch:(pos + 1) * effective_batch].tolist()


def collate(examples, pad_id: int, device) -> dict:
    width = max(len(e.input_ids) for e in examples)
    ids = torch.full((len(examples), width), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    labels = torch.full_like(ids, -100)
    for i, e in enumerate(examples):
        row = torch.tensor(e.input_ids, dtype=torch.long)
        ids[i, :len(row)], mask[i, :len(row)] = row, 1
        labels[i, e.prompt_len:len(row)] = row[e.prompt_len:]
    return {"input_ids": ids.to(device), "attention_mask": mask.to(device), "labels": labels.to(device)}


def target_loss_sum(model, batch: dict) -> torch.Tensor:
    """Summed loss on target tokens, computed here from hidden states.

    Logits are computed only where a label exists: Gemma has 262 thousand tokens in the vocabulary, and logits of the whole batch would take
    gigabytes. Layers, LoRA and the cast of logits to float32 are the same as in the forward of the model, so the loss is the same (tested).
    """
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = base.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False).last_hidden_state
    target = batch["labels"][:, 1:]
    logits = base.lm_head(hidden[:, :-1][target != -100])
    return torch.nn.functional.cross_entropy(logits.float(), target[target != -100], reduction="sum")


def backward_batch(model, examples, physical_batch: int, pad_id: int, device, autocast, n_items=None,
                   own_loss: bool = False) -> float:
    """Gradient of the effective batch in parts. Returns the mean loss per target token."""
    n_items = n_items or sum(e.n_targets for e in examples)
    examples = sorted(examples, key=lambda e: -len(e.input_ids))  # less padding, the sum is not affected
    total = 0.0
    for i in range(0, len(examples), physical_batch):
        batch = collate(examples[i:i + physical_batch], pad_id, device)
        with autocast():
            if own_loss:
                loss = target_loss_sum(model, batch) / n_items
            else:
                loss = model(**batch, use_cache=False, num_items_in_batch=torch.tensor(n_items, device=device)).loss
        loss.backward()
        total += float(loss.detach())
    return total


@torch.no_grad()
def mean_loss(model, examples, physical_batch: int, pad_id: int, device, autocast) -> float:
    """Mean loss per target token without gradients. The training state, including RNG, does not change.

    The forward of the model cannot be used: a call without labels switches the torch.compile mode in Unsloth, which would affect training.
    """
    rng, training = ckpt.rng_state(), model.training
    model.eval()  # also switches off gradient checkpointing
    try:
        examples, total = sorted(examples, key=lambda e: -len(e.input_ids)), 0.0
        for i in range(0, len(examples), physical_batch):
            with autocast():
                total += float(target_loss_sum(model, collate(examples[i:i + physical_batch], pad_id, device)))
    finally:
        model.train(training)
        ckpt.set_rng_state(rng)
    return total / sum(e.n_targets for e in examples)


def check_loss_scaling(model, example, pad_id, device, autocast, own_loss: bool = False) -> None:
    """num_items_in_batch must divide the gradient. If the model ignores it, accumulation gives a wrong scale."""
    norms = []
    for k in (1, 2):
        model.zero_grad(set_to_none=True)
        backward_batch(model, [example], 1, pad_id, device, autocast, n_items=k * example.n_targets, own_loss=own_loss)
        norms.append(math.sqrt(sum(float(p.grad.float().pow(2).sum()) for p in ckpt.trainable(model).values()
                                   if p.grad is not None)))
    model.zero_grad(set_to_none=True)
    ratio = norms[0] / max(norms[1], 1e-12)
    if not 1.9 < ratio < 2.1:
        raise RuntimeError(f"The model ignores num_items_in_batch: gradient norm ratio {ratio:.3f} instead of 2")


def train_loop(model, examples, cfg: RunConfig, *, pad_id: int, physical_batch: int, device, ckpt_root,
               identity: dict, store=None, autocast=contextlib.nullcontext, resume_from=None, stop_after=None,
               on_oom=lambda: None, val_examples=()) -> dict:
    """Runs training to the end or to step stop_after (needed to test resuming).

    The loss on val_examples is computed after every epoch for monitoring only: nothing is selected by it.
    """
    from transformers import get_linear_schedule_with_warmup
    epoch_steps = steps_per_epoch(len(examples), cfg.effective_batch)
    total_steps = cfg.epochs * epoch_steps
    params = list(ckpt.trainable(model).values())
    optimizer = make_optimizer(cfg, params)
    scheduler = get_linear_schedule_with_warmup(optimizer, cfg.warmup_steps, total_steps)
    step, history, val_history = 0, [], []
    if resume_from is not None:
        step, history, val_history = ckpt.load_checkpoint(resume_from, model, optimizer, scheduler, identity)
        log(f"Resuming from step {step} of {total_steps}, physical batch {physical_batch}")
    uploader = ckpt.CheckpointUploader(ckpt_root, store, log)

    def validate() -> None:
        started = time.time()
        try:
            model.zero_grad(set_to_none=True)  # the gradients of the step are no longer needed but occupy memory
            loss = mean_loss(model, val_examples, physical_batch, pad_id, device, autocast)
            if not math.isfinite(loss):
                raise RuntimeError(f"got {loss}")
        except Exception as e:  # this is monitoring, it must not stop training
            log(f"WARNING: dev loss was not computed ({type(e).__name__}: {str(e)[:300]}). Training continues")
            return
        val_history.append({"step": step, "loss": round(loss, 5)})
        log(f"epoch {step // epoch_steps}/{cfg.epochs}: mean dev loss {loss:.4f} (monitoring only), "
            f"{len(val_examples)} sentences, {time.time() - started:.0f} s")

    def last_checkpoint() -> str:
        path = ckpt.latest_local(ckpt_root)
        return f"Last written checkpoint: {path.name}" if path else "No checkpoints yet"

    model.train()
    last_save, window, logged = time.time(), time.time(), step
    try:
        while step < total_steps and (stop_after is None or step < stop_after):
            batch = [examples[i] for i in batch_indices(step, len(examples), cfg.effective_batch, cfg.seed)]
            loss = None
            while loss is None:
                model.zero_grad(set_to_none=True)
                try:
                    loss = backward_batch(model, batch, physical_batch, pad_id, device, autocast, own_loss=cfg.model["own_loss"])
                except torch.OutOfMemoryError:
                    if physical_batch == 1:
                        raise
                if loss is None:  # outside except: the traceback would keep tensors in memory
                    physical_batch = max(1, physical_batch // 2)
                    log(f"Out of GPU memory, repeating the step with physical batch {physical_batch}")
                    model.zero_grad(set_to_none=True)
                    gc.collect()
                    on_oom()
            if not math.isfinite(loss):
                raise RuntimeError(f"Step {step + 1}: loss {loss}. {last_checkpoint()}")
            norm = float(torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm))
            if not math.isfinite(norm):
                raise RuntimeError(f"Step {step + 1}: gradient norm {norm}. {last_checkpoint()}")
            lr = scheduler.get_last_lr()[0]
            optimizer.step()
            scheduler.step()
            step += 1
            history.append({"step": step, "loss": round(loss, 5), "grad_norm": round(norm, 4), "lr": lr})
            if step % 10 == 0 or step in (1, total_steps) or cfg.smoke_test:
                peak = (f", peak memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB "
                        f"(reserved {torch.cuda.max_memory_reserved() / 2**30:.1f})") if torch.cuda.is_available() else ""
                log(f"step {step}/{total_steps} loss {loss:.4f} lr {lr:.2e} norm {norm:.2f}, "
                    f"{(time.time() - window) / (step - logged):.1f} s/step{peak}")
                window, logged = time.time(), step
            if val_examples and step % epoch_steps == 0:  # before the checkpoint, so that it includes the number
                started = time.time()
                validate()
                window += time.time() - started
            by_steps = cfg.checkpoint_every_steps and step % cfg.checkpoint_every_steps == 0
            by_time = time.time() - last_save > cfg.checkpoint_minutes * 60
            if step < total_steps and (by_steps or by_time or step == stop_after):
                uploader.submit(ckpt.save_checkpoint(ckpt_root, step, model, optimizer, scheduler, identity, history,
                                                     val_history))
                last_save = time.time()
    finally:
        if step == total_steps:
            uploader.cancel()  # only the adapter is needed from here on
        elif not uploader.wait(0):  # stop or error: the last checkpoint must reach Yandex Disk
            log("Waiting for the checkpoint upload to finish")
            uploader.wait()
    return {"step": step, "total_steps": total_steps, "history": history, "val_history": val_history,
            "steps_per_epoch": epoch_steps, "physical_batch": physical_batch,
            "uploader": uploader, "upload_error": str(uploader.last_error) if uploader.last_error else None}


def make_optimizer(cfg: RunConfig, params):
    kw = dict(lr=cfg.learning_rate, betas=(0.9, 0.999), eps=1e-8, weight_decay=cfg.weight_decay)
    if cfg.optim == "adamw_8bit":
        import bitsandbytes as bnb
        return bnb.optim.AdamW8bit(params, **kw)
    if cfg.optim == "adamw_torch":
        return torch.optim.AdamW(params, **kw)
    raise ValueError(f"optim: {cfg.optim!r}")


# ---------- Model ----------
def load_model(cfg: RunConfig):
    path = str(cfg.base_model_dir)
    if cfg.backend == "unsloth":
        from unsloth import FastModel
        model, _ = FastModel.from_pretrained(model_name=path, max_seq_length=cfg.max_seq_length,
                                             load_in_4bit=True, full_finetuning=False)
        model = FastModel.get_peft_model(
            model, finetune_vision_layers=False, finetune_language_layers=True, finetune_attention_modules=True,
            finetune_mlp_modules=True, r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=0, bias="none",
            random_state=cfg.seed)
        model.for_training()
    else:
        model = add_lora(load_hf_base(path), cfg)
    check_lora_modules(model)
    return model


def load_hf_base(path: str):
    """Fallback without Unsloth: the same weights and LoRA with plain transformers and peft."""
    from transformers import AutoModelForImageTextToText
    return AutoModelForImageTextToText.from_pretrained(path, device_map={"": 0}, dtype=torch.bfloat16,
                                                       attn_implementation="sdpa")


def add_lora(model, cfg: RunConfig):
    from peft import LoraConfig, get_peft_model
    # prepare_model_for_kbit_training is not called: it casts norms and embeddings to float32, while in the authors' setup
    # (Unsloth) they stay in bf16. The base weights are frozen by get_peft_model.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    torch.manual_seed(cfg.seed)
    model = get_peft_model(model, LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
        target_modules=rf".*language_model.*\.(?:{'|'.join(LORA_LEAVES)})"))
    for p in ckpt.trainable(model).values():
        p.data = p.data.float()
    return model


def check_lora_modules(model) -> None:
    """LoRA must be attached to seven layers of every block of the language model and nowhere else."""
    names = [n.split(".lora_A.")[0] for n in ckpt.trainable(model) if ".lora_A." in n]
    n_layers = n_text_layers(model)
    extra = [n for n in ckpt.trainable(model) if ".lora_A." not in n and ".lora_B." not in n]
    wrong = [n for n in names if "vision" in n or n.rsplit(".", 1)[-1] not in LORA_LEAVES]
    if len(names) != 7 * n_layers or extra or wrong:
        raise RuntimeError(f"LoRA: {len(names)} modules instead of {7 * n_layers}, unexpected {(extra + wrong)[:4]}")
    # The names that will appear in the adapter file: a problem should be found before training, not after.
    check_adapter_names((n.replace(".default.", ".") for n in ckpt.trainable(model)), n_layers)


def n_text_layers(model) -> int:
    return getattr(model.config, "text_config", model.config).num_hidden_layers


def check_adapter_names(names, n_layers: int) -> None:
    """Weight names are understood by vLLM, and A and B exist for each of the seven layers of every block."""
    names = list(names)
    wrong = [n for n in names if not ADAPTER_KEY.fullmatch(n)]
    if wrong:
        raise RuntimeError(f"Adapter weight names do not fit vLLM, it would silently answer with the base model: "
                           f"{len(wrong)} of {len(names)}, for example {wrong[:2]}")
    got = {(int(m[1]), m[2], m[3]) for m in map(ADAPTER_KEY.fullmatch, names)}
    want = {(i, leaf, part) for i in range(n_layers) for leaf in LORA_LEAVES for part in "AB"}
    if got != want:
        raise RuntimeError(f"The adapter has {len(got)} tensors instead of {len(want)}: missing {sorted(want - got)[:3]}, "
                           f"unexpected {sorted(got - want)[:3]}")


def check_adapter_weights(tensors: dict, n_layers: int) -> dict:
    """Check of the final file. A zero lora_B means that the layer was not trained: LoRA starts with B = 0."""
    check_adapter_names(tensors, n_layers)
    bad = [k for k, t in tensors.items() if not bool(torch.isfinite(t).all())]
    if bad:
        raise RuntimeError(f"NaN or infinity in the adapter: {len(bad)} tensors, for example {bad[0]}")
    b_names = [k for k in tensors if ".lora_B." in k]
    zero = [k for k in b_names if not bool(tensors[k].any())]
    if len(zero) == len(b_names):
        raise RuntimeError("All lora_B are zero: the adapter was not trained and does not change the answers")
    if zero:
        log(f"WARNING: zero lora_B in {len(zero)} modules of {len(b_names)}, for example {zero[0]}")
    rms = math.sqrt(sum(float(tensors[k].float().pow(2).sum()) for k in b_names) / sum(tensors[k].numel() for k in b_names))
    return {"modules": len(b_names), "zero_lora_B_modules": len(zero), "lora_B_rms": rms}


def save_adapter(model, out_dir, cfg: RunConfig, meta: dict) -> Path:
    """Final adapter in PEFT format. Weights in bf16: vLLM casts them to this type anyway, and they take half the space."""
    from safetensors.torch import load_file, save_file
    out, tmp = Path(out_dir), Path(out_dir).with_name("adapter.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(str(tmp), save_embedding_layers=False)
    weights = tmp / "adapter_model.safetensors"
    tensors = {k: v.to(torch.bfloat16).contiguous() for k, v in load_file(str(weights)).items()}
    meta = {**meta, "adapter_weights": check_adapter_weights(tensors, n_text_layers(model))}
    log(f"Adapter verified: {meta['adapter_weights']}")
    save_file(tensors, str(weights), metadata={"format": "pt"})
    conf = json.loads((tmp / "adapter_config.json").read_text(encoding="utf-8"))
    conf["base_model_name_or_path"], conf["revision"] = cfg.model["repo"], cfg.model["revision"]
    (tmp / "adapter_config.json").write_text(json.dumps(conf, indent=2, ensure_ascii=False), encoding="utf-8")
    (tmp / "README.md").unlink(missing_ok=True)
    (tmp / "train_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    return out


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--physical-batch", type=int, default=0, help="0 — use the GPU profile")
    parser.add_argument("--stop-after", type=int, default=None, help="stop after this step (to test resuming)")
    args = parser.parse_args(argv)
    cfg = RunConfig.load(args.config)
    store = ckpt.store_from_env(cfg, log)
    ready = fetch_adapter(cfg, store, log)
    if ready is not None:
        publish_or_warn(cfg, store, ready, log)
        log("Training is already finished, the adapter is in place")
        return
    profile = current_profile(cfg)
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError(f"{torch.cuda.get_device_name(0)} has no hardware bf16 support")
    physical = args.physical_batch or profile.physical_batch
    log(f"GPU {torch.cuda.get_device_name(0)}, profile {profile.name}, physical batch {physical}, "
        f"effective {cfg.effective_batch}")

    from .data import longest_examples, train_records, val_records
    from .prompting import encode_example, load_get_prompt, load_tokenizer
    if cfg.backend == "unsloth":
        import unsloth  # noqa: F401  # Unsloth asks to be imported before transformers
    set_seed(cfg.seed)
    tokenizer, get_prompt = load_tokenizer(cfg.base_model_dir), load_get_prompt(cfg.helper_path)
    examples = [encode_example(r, cfg, tokenizer, get_prompt) for r in train_records(cfg)]
    if cfg.smoke_test and cfg.smoke_longest:
        examples = longest_examples(examples, cfg.smoke_train_examples)
        log(f"Smoke test on the {len(examples)} longest train examples: checks the peak GPU memory")
    val_examples = [encode_example(r, cfg, tokenizer, get_prompt) for r in val_records(cfg)]
    lengths = [len(e.input_ids) for e in examples]
    identity = {**cfg.train_identity(), "data_digest": digest([[e.id, e.input_ids, e.prompt_len] for e in examples])}
    log(f"Examples {len(examples)}, mean tokens {np.mean(lengths):.0f}, maximum {max(lengths)}")
    first = examples[0]
    if val_examples:
        log(f"Dev loss is computed after every epoch, {len(val_examples)} sentences. It does not affect training")
    log("Start of an example: " + repr(tokenizer.decode(first.input_ids[:12])))
    log("Only the answer is trained: " + repr(tokenizer.decode(first.input_ids[first.prompt_len:])))

    root = cfg.run_dir / "checkpoints"
    resume = ckpt.fetch_latest(root, store, log)
    model = load_model(cfg)
    n_params = sum(p.numel() for p in ckpt.trainable(model).values())
    log(f"Trainable parameters {n_params / 1e6:.1f}M, {torch.cuda.memory_allocated() / 2**30:.1f} GiB in use")

    def autocast():
        return torch.autocast(DEVICE, dtype=torch.bfloat16)

    def on_oom():
        if cfg.backend == "unsloth":
            from unsloth_zoo.gradient_checkpointing import reset_unsloth_gradient_checkpointing_buffers
            reset_unsloth_gradient_checkpointing_buffers()
        torch.cuda.empty_cache()

    pad_id = tokenizer.pad_token_id
    check_loss_scaling(model, first, pad_id, DEVICE, autocast, own_loss=cfg.model["own_loss"])
    started = time.time()
    result = train_loop(model, examples, cfg, pad_id=pad_id, physical_batch=physical, device=DEVICE, ckpt_root=root,
                        identity=identity, store=store, autocast=autocast, resume_from=resume,
                        stop_after=args.stop_after, on_oom=on_oom, val_examples=val_examples)
    if result["step"] < result["total_steps"]:
        if store is not None and result["upload_error"]:
            raise RuntimeError(f"Stopped at step {result['step']}, but the checkpoint was not uploaded: {result['upload_error']}")
        log(f"Stopped at step {result['step']} by --stop-after")
        return
    version = Path(__file__).resolve().parents[2] / CODE_VERSION  # generation may run on another version of the code
    meta = {"identity": identity, "code_version": json.loads(version.read_text(encoding="utf-8")) if version.exists() else None,
            "steps": result["step"], "physical_batch_last": result["physical_batch"],
            "gpu_last": torch.cuda.get_device_name(0), "seconds_this_session": round(time.time() - started),
            "peak_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "peak_memory_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2),
            "steps_per_epoch": result["steps_per_epoch"], "history": result["history"], "val_history": result["val_history"]}
    path = save_adapter(model, cfg.run_dir / "adapter", cfg, meta)
    log(f"Training finished in {(time.time() - started) / 60:.0f} min in this session, peak GPU memory "
        f"{meta['peak_memory_gib']} GiB (reserved {meta['peak_memory_reserved_gib']} GiB), "
        f"longest example {max(lengths)} tokens, adapter {path}")
    if store is not None:
        result["uploader"].wait(30)  # the upload is cancelled and stops at the next block
        result["uploader"].drop_incomplete()
    publish_or_warn(cfg, store, path, log)


if __name__ == "__main__":
    os.environ.setdefault("UNSLOTH_DISABLE_STATISTICS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main(sys.argv[1:])
