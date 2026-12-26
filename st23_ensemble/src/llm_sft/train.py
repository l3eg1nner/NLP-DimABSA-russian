"""Обучение LoRA с продолжением после обрыва.

Цикл свой, а не SFTTrainer: при продолжении Trainer берёт физический батч из чекпойнта, и на другой карте
эффективный батч перестал бы быть 16. Здесь всё считается от номера шага оптимизатора. Арифметика шага та же,
что у Trainer (проверено тестом): сумма потерь делится на число целевых токенов во всём эффективном батче,
clip 1.0, AdamW, линейный спад после warmup.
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
# Имена, которые vLLM 0.14.1 переводит в свои для Mistral3 и Gemma3 (hf_to_vllm_mapper: model.language_model. ->
# language_model.model.). Веса с другими именами он молча не применяет.
ADAPTER_KEY = re.compile(r"base_model\.model\.model\.language_model\.layers\.(\d+)\.(?:self_attn|mlp)\."
                         rf"({'|'.join(LORA_LEAVES)})\.lora_([AB])\.weight")


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


# ---------- Порядок примеров и шаг ----------
def steps_per_epoch(n: int, effective_batch: int) -> int:
    return math.ceil(n / effective_batch)  # неполный последний батч тоже даёт шаг, как в Trainer


def batch_indices(step: int, n: int, effective_batch: int, seed: int) -> list[int]:
    """Примеры шага step (с нуля). Зависит только от сида и номера шага."""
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
    """Сумма потерь на целевых токенах, посчитанная нами по скрытым состояниям.

    Логиты считаются только там, где есть метка: у Gemma в словаре 262 тысячи токенов, и логиты всего батча заняли бы
    гигабайты. Слои, LoRA и приведение логитов к float32 те же, что в forward модели, поэтому и потери те же (тест).
    """
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = base.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False).last_hidden_state
    target = batch["labels"][:, 1:]
    logits = base.lm_head(hidden[:, :-1][target != -100])
    return torch.nn.functional.cross_entropy(logits.float(), target[target != -100], reduction="sum")


def backward_batch(model, examples, physical_batch: int, pad_id: int, device, autocast, n_items=None,
                   own_loss: bool = False) -> float:
    """Градиент эффективного батча по частям. Возвращает среднюю потерю на целевой токен."""
    n_items = n_items or sum(e.n_targets for e in examples)
    examples = sorted(examples, key=lambda e: -len(e.input_ids))  # меньше паддинга, на сумму не влияет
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
    """Средняя потеря на целевой токен без градиентов. Состояние обучения, включая RNG, не меняется.

    Через forward модели считать нельзя: вызов без меток меняет в Unsloth режим torch.compile, и это задело бы обучение.
    """
    rng, training = ckpt.rng_state(), model.training
    model.eval()  # заодно выключает gradient checkpointing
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
    """num_items_in_batch должен делить градиент. Если модель его игнорирует, накопление даёт неверный масштаб."""
    norms = []
    for k in (1, 2):
        model.zero_grad(set_to_none=True)
        backward_batch(model, [example], 1, pad_id, device, autocast, n_items=k * example.n_targets, own_loss=own_loss)
        norms.append(math.sqrt(sum(float(p.grad.float().pow(2).sum()) for p in ckpt.trainable(model).values()
                                   if p.grad is not None)))
    model.zero_grad(set_to_none=True)
    ratio = norms[0] / max(norms[1], 1e-12)
    if not 1.9 < ratio < 2.1:
        raise RuntimeError(f"Модель не учитывает num_items_in_batch: отношение норм градиента {ratio:.3f} вместо 2")


def train_loop(model, examples, cfg: RunConfig, *, pad_id: int, physical_batch: int, device, ckpt_root,
               identity: dict, store=None, autocast=contextlib.nullcontext, resume_from=None, stop_after=None,
               on_oom=lambda: None, val_examples=()) -> dict:
    """Доводит обучение до конца или до шага stop_after (он нужен для проверки продолжения).

    Потери на val_examples считаются после каждой эпохи только для наблюдения: по ним ничего не выбирается.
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
        log(f"Продолжаю с шага {step} из {total_steps}, физический батч {physical_batch}")
    uploader = ckpt.CheckpointUploader(ckpt_root, store, log)

    def validate() -> None:
        started = time.time()
        try:
            model.zero_grad(set_to_none=True)  # градиенты шага уже не нужны, а память занимают
            loss = mean_loss(model, val_examples, physical_batch, pad_id, device, autocast)
            if not math.isfinite(loss):
                raise RuntimeError(f"получилось {loss}")
        except Exception as e:  # это наблюдение, останавливать из-за него обучение нельзя
            log(f"ВНИМАНИЕ: потери на dev не посчитаны ({type(e).__name__}: {str(e)[:300]}). Обучение идёт дальше")
            return
        val_history.append({"step": step, "loss": round(loss, 5)})
        log(f"эпоха {step // epoch_steps}/{cfg.epochs}: средние потери на dev {loss:.4f} (только наблюдение), "
            f"{len(val_examples)} предложений, {time.time() - started:.0f} с")

    def last_checkpoint() -> str:
        path = ckpt.latest_local(ckpt_root)
        return f"Последний записанный чекпойнт: {path.name}" if path else "Чекпойнтов ещё нет"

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
                if loss is None:  # вне except: трассировка держала бы тензоры в памяти
                    physical_batch = max(1, physical_batch // 2)
                    log(f"Не хватило видеопамяти, повторяю шаг с физическим батчем {physical_batch}")
                    model.zero_grad(set_to_none=True)
                    gc.collect()
                    on_oom()
            if not math.isfinite(loss):
                raise RuntimeError(f"Шаг {step + 1}: потеря {loss}. {last_checkpoint()}")
            norm = float(torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm))
            if not math.isfinite(norm):
                raise RuntimeError(f"Шаг {step + 1}: норма градиента {norm}. {last_checkpoint()}")
            lr = scheduler.get_last_lr()[0]
            optimizer.step()
            scheduler.step()
            step += 1
            history.append({"step": step, "loss": round(loss, 5), "grad_norm": round(norm, 4), "lr": lr})
            if step % 10 == 0 or step in (1, total_steps) or cfg.smoke_test:
                peak = (f", пик памяти {torch.cuda.max_memory_allocated() / 2**30:.1f} ГиБ "
                        f"(reserved {torch.cuda.max_memory_reserved() / 2**30:.1f})") if torch.cuda.is_available() else ""
                log(f"шаг {step}/{total_steps} loss {loss:.4f} lr {lr:.2e} норма {norm:.2f}, "
                    f"{(time.time() - window) / (step - logged):.1f} с/шаг{peak}")
                window, logged = time.time(), step
            if val_examples and step % epoch_steps == 0:  # до чекпойнта, чтобы число в него попало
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
            uploader.cancel()  # дальше нужен только адаптер
        elif not uploader.wait(0):  # остановка или ошибка: последний чекпойнт должен попасть на Диск
            log("Жду окончания загрузки чекпойнта")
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


# ---------- Модель ----------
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
    """Запасной путь без Unsloth: те же веса и LoRA обычными transformers и peft."""
    from transformers import AutoModelForImageTextToText
    return AutoModelForImageTextToText.from_pretrained(path, device_map={"": 0}, dtype=torch.bfloat16,
                                                       attn_implementation="sdpa")


def add_lora(model, cfg: RunConfig):
    from peft import LoraConfig, get_peft_model
    # prepare_model_for_kbit_training не вызываем: он переводит нормы и эмбеддинги в float32, а у авторов
    # (Unsloth) они остаются в bf16. Базовые веса замораживает get_peft_model.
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
    """LoRA должна стоять на семи слоях каждого блока языковой модели и нигде больше."""
    names = [n.split(".lora_A.")[0] for n in ckpt.trainable(model) if ".lora_A." in n]
    n_layers = n_text_layers(model)
    extra = [n for n in ckpt.trainable(model) if ".lora_A." not in n and ".lora_B." not in n]
    wrong = [n for n in names if "vision" in n or n.rsplit(".", 1)[-1] not in LORA_LEAVES]
    if len(names) != 7 * n_layers or extra or wrong:
        raise RuntimeError(f"LoRA: {len(names)} модулей вместо {7 * n_layers}, лишние {(extra + wrong)[:4]}")
    # Те же имена, что окажутся в файле адаптера: лучше узнать о проблеме до обучения, чем после.
    check_adapter_names((n.replace(".default.", ".") for n in ckpt.trainable(model)), n_layers)


def n_text_layers(model) -> int:
    return getattr(model.config, "text_config", model.config).num_hidden_layers


def check_adapter_names(names, n_layers: int) -> None:
    """Имена весов такие, какие понимает vLLM, и есть A и B для каждого из семи слоёв каждого блока."""
    names = list(names)
    wrong = [n for n in names if not ADAPTER_KEY.fullmatch(n)]
    if wrong:
        raise RuntimeError(f"Имена весов адаптера не подходят vLLM, он молча ответил бы базовой моделью: "
                           f"{len(wrong)} из {len(names)}, например {wrong[:2]}")
    got = {(int(m[1]), m[2], m[3]) for m in map(ADAPTER_KEY.fullmatch, names)}
    want = {(i, leaf, part) for i in range(n_layers) for leaf in LORA_LEAVES for part in "AB"}
    if got != want:
        raise RuntimeError(f"В адаптере {len(got)} тензоров вместо {len(want)}: нет {sorted(want - got)[:3]}, "
                           f"лишние {sorted(got - want)[:3]}")


def check_adapter_weights(tensors: dict, n_layers: int) -> dict:
    """Проверка итогового файла. Нулевая lora_B означает, что слой не обучился: LoRA начинается с B = 0."""
    check_adapter_names(tensors, n_layers)
    bad = [k for k, t in tensors.items() if not bool(torch.isfinite(t).all())]
    if bad:
        raise RuntimeError(f"В адаптере NaN или бесконечность: {len(bad)} тензоров, например {bad[0]}")
    b_names = [k for k in tensors if ".lora_B." in k]
    zero = [k for k in b_names if not bool(tensors[k].any())]
    if len(zero) == len(b_names):
        raise RuntimeError("Все lora_B нулевые: адаптер не обучился и ничего не меняет в ответах")
    if zero:
        log(f"ВНИМАНИЕ: нулевая lora_B в {len(zero)} модулях из {len(b_names)}, например {zero[0]}")
    rms = math.sqrt(sum(float(tensors[k].float().pow(2).sum()) for k in b_names) / sum(tensors[k].numel() for k in b_names))
    return {"modules": len(b_names), "zero_lora_B_modules": len(zero), "lora_B_rms": rms}


def save_adapter(model, out_dir, cfg: RunConfig, meta: dict) -> Path:
    """Итоговый адаптер в формате PEFT. Веса в bf16: vLLM всё равно приводит их к этому типу, а места вдвое меньше."""
    from safetensors.torch import load_file, save_file
    out, tmp = Path(out_dir), Path(out_dir).with_name("adapter.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(str(tmp), save_embedding_layers=False)
    weights = tmp / "adapter_model.safetensors"
    tensors = {k: v.to(torch.bfloat16).contiguous() for k, v in load_file(str(weights)).items()}
    meta = {**meta, "adapter_weights": check_adapter_weights(tensors, n_text_layers(model))}
    log(f"Адаптер проверен: {meta['adapter_weights']}")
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
    parser.add_argument("--physical-batch", type=int, default=0, help="0 — взять из профиля карты")
    parser.add_argument("--stop-after", type=int, default=None, help="остановиться после шага (проверка продолжения)")
    args = parser.parse_args(argv)
    cfg = RunConfig.load(args.config)
    store = ckpt.store_from_env(cfg, log)
    ready = fetch_adapter(cfg, store, log)
    if ready is not None:
        publish_or_warn(cfg, store, ready, log)
        log("Обучение уже закончено, адаптер на месте")
        return
    profile = current_profile(cfg)
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError(f"{torch.cuda.get_device_name(0)} не поддерживает bf16 аппаратно")
    physical = args.physical_batch or profile.physical_batch
    log(f"Карта {torch.cuda.get_device_name(0)}, профиль {profile.name}, физический батч {physical}, "
        f"эффективный {cfg.effective_batch}")

    from .data import longest_examples, train_records, val_records
    from .prompting import encode_example, load_get_prompt, load_tokenizer
    if cfg.backend == "unsloth":
        import unsloth  # noqa: F401  # Unsloth просит импортировать его раньше transformers
    set_seed(cfg.seed)
    tokenizer, get_prompt = load_tokenizer(cfg.base_model_dir), load_get_prompt(cfg.helper_path)
    examples = [encode_example(r, cfg, tokenizer, get_prompt) for r in train_records(cfg)]
    if cfg.smoke_test and cfg.smoke_longest:
        examples = longest_examples(examples, cfg.smoke_train_examples)
        log(f"Быстрая проверка на {len(examples)} самых длинных примерах train: так проверяется пик видеопамяти")
    val_examples = [encode_example(r, cfg, tokenizer, get_prompt) for r in val_records(cfg)]
    lengths = [len(e.input_ids) for e in examples]
    identity = {**cfg.train_identity(), "data_digest": digest([[e.id, e.input_ids, e.prompt_len] for e in examples])}
    log(f"Примеров {len(examples)}, токенов в среднем {np.mean(lengths):.0f}, максимум {max(lengths)}")
    first = examples[0]
    if val_examples:
        log(f"Потери на dev считаются после каждой эпохи, предложений {len(val_examples)}. На обучение они не влияют")
    log("Начало примера: " + repr(tokenizer.decode(first.input_ids[:12])))
    log("Учится только ответ: " + repr(tokenizer.decode(first.input_ids[first.prompt_len:])))

    root = cfg.run_dir / "checkpoints"
    resume = ckpt.fetch_latest(root, store, log)
    model = load_model(cfg)
    n_params = sum(p.numel() for p in ckpt.trainable(model).values())
    log(f"Обучаемых параметров {n_params / 1e6:.1f} млн, занято {torch.cuda.memory_allocated() / 2**30:.1f} ГиБ")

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
            raise RuntimeError(f"Остановка на шаге {result['step']}, но чекпойнт не загружен: {result['upload_error']}")
        log(f"Остановлено на шаге {result['step']} по --stop-after")
        return
    version = Path(__file__).resolve().parents[2] / CODE_VERSION  # генерация может идти на другой версии кода
    meta = {"identity": identity, "code_version": json.loads(version.read_text(encoding="utf-8")) if version.exists() else None,
            "steps": result["step"], "physical_batch_last": result["physical_batch"],
            "gpu_last": torch.cuda.get_device_name(0), "seconds_this_session": round(time.time() - started),
            "peak_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "peak_memory_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2),
            "steps_per_epoch": result["steps_per_epoch"], "history": result["history"], "val_history": result["val_history"]}
    path = save_adapter(model, cfg.run_dir / "adapter", cfg, meta)
    log(f"Обучение закончено за {(time.time() - started) / 60:.0f} мин в этом сеансе, пик видеопамяти "
        f"{meta['peak_memory_gib']} ГиБ (reserved {meta['peak_memory_reserved_gib']} ГиБ), "
        f"самый длинный пример {max(lengths)} токенов, адаптер {path}")
    if store is not None:
        result["uploader"].wait(30)  # загрузка отменена и прерывается на ближайшем блоке
        result["uploader"].drop_incomplete()
    publish_or_warn(cfg, store, path, log)


if __name__ == "__main__":
    os.environ.setdefault("UNSLOTH_DISABLE_STATISTICS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main(sys.argv[1:])
