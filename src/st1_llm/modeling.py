"""Qwen LoRA models, independent of the experiment and data splits."""
import re

import numpy as np
import torch
from torch import nn

from .recipe import training_recipe


class RegressionHead(nn.Module):
    def __init__(self, backbone, dropout=.1):
        super().__init__()
        self.backbone = backbone
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(backbone.config.hidden_size, 2)

    def forward(self, attention_mask, input_ids=None, inputs_embeds=None):
        state = self.backbone(input_ids=input_ids, inputs_embeds=inputs_embeds,
                              attention_mask=attention_mask, use_cache=False).last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (state.float() * mask).sum(1) / mask.sum(1).clamp(min=1)
        return 1 + 8 * self.head(self.dropout(pooled)).sigmoid()


def prompt(example):
    text = f"[ASPECT] {example.aspect} [/ASPECT]\n[TEXT] {example.text} [/TEXT]"
    return text


def parse_generation(text):
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*#\s*(\d+(?:\.\d+)?)\s*", text)
    if match is None:
        return None
    va = tuple(map(float, match.groups()))
    return va if all(1 <= v <= 9 for v in va) else None


class Batches:
    def __init__(self, tokenizer, config):
        self.tokenizer = tokenizer
        self.generation = config["method"] == "generation"
        self.max_length = config["max_length"]
        self.target_tokens = 20 if self.generation else 0
        self.tokenizer.padding_side = "left" if self.generation else "right"

    def __call__(self, examples, va=None):
        t = self.tokenizer
        suffix = t("\nEstimate valence and arousal on a scale from 1 to 9. Reply with V#A only.\n",
                   add_special_tokens=False)["input_ids"] if self.generation else []
        tokens = t([prompt(x) for x in examples],
                   max_length=self.max_length - self.target_tokens - len(suffix),
                   truncation=True)["input_ids"]
        tokens = [row + suffix for row in tokens]
        if self.generation and va is not None:
            targets = t([f"{v:.2f}#{a:.2f}" for v, a in va],
                        add_special_tokens=False)["input_ids"]
            targets = [row + [t.eos_token_id] for row in targets]
            if any(len(row) > self.target_tokens for row in targets):
                raise ValueError("Generation answer exceeds reserved token budget")
            lengths = [len(row) for row in tokens]
            tokens = [p + y for p, y in zip(tokens, targets, strict=True)]
        batch = dict(t.pad({"input_ids": tokens}, padding=True, return_tensors="pt"))
        if va is not None and self.generation:
            labels = batch["input_ids"].clone()
            for row, length, mask in zip(labels, lengths, batch["attention_mask"], strict=True):
                padding = int((mask == 0).sum())
                row[:padding + length] = -100
            batch["labels"] = labels
        return batch


def load_model(config, checkpoint=None):
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    recipe = config.get("recipe") or training_recipe(config["method"])
    device = config["device"]
    generation = config["method"] == "generation"
    quantized = config["profile"] in {"l4", "t4"}
    dtype = torch.float32
    if device == "cuda":
        dtype = torch.float16 if config["profile"] == "t4" else torch.bfloat16
    revision = config["model_revision"]
    tokenizer = AutoTokenizer.from_pretrained(
        str(checkpoint / "tokenizer") if checkpoint else config["model"],
        **({} if checkpoint else {"revision": revision}))
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs = {"revision": revision, "torch_dtype": dtype, "use_safetensors": True}
    if quantized:
        kwargs.update(device_map={"": 0}, quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True))
    factory = AutoModelForCausalLM if generation else AutoModel
    base = factory.from_pretrained(config["model"], **kwargs)
    base.config.pad_token_id = tokenizer.pad_token_id
    base.config.use_cache = False
    if quantized:
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
    else:
        base.to(device)
    if config["checkpointing"]:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if checkpoint:
        adapter = PeftModel.from_pretrained(base, checkpoint / "adapter", is_trainable=True)
    else:
        adapter = get_peft_model(base, LoraConfig(
            task_type="CAUSAL_LM" if generation else "FEATURE_EXTRACTION",
            r=recipe["lora_rank"], lora_alpha=recipe["lora_alpha"], lora_dropout=recipe["lora_dropout"],
            bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    if generation:
        return adapter, tokenizer
    model = RegressionHead(adapter, recipe["head_dropout"])
    model.head.to(device)
    if checkpoint:
        model.head.load_state_dict(torch.load(checkpoint / "head.pt", weights_only=True, map_location=device))
    return model, tokenizer


def save_model(model, tokenizer, config, path):
    path.mkdir(parents=True, exist_ok=True)
    adapter = model if config["method"] == "generation" else model.backbone
    adapter.save_pretrained(path / "adapter")
    tokenizer.save_pretrained(path / "tokenizer")
    if config["method"] == "regression":
        torch.save(model.head.state_dict(), path / "head.pt")


def regression_loss(model, batch, labels, config):
    recipe = config.get("recipe") or training_recipe("regression")

    def huber(pred):
        return nn.functional.smooth_l1_loss(pred, labels, beta=recipe["huber_beta"])

    first = model(**batch)
    loss = huber(first)
    if config["rdrop"]:
        second = model(**batch)
        loss = .5 * (loss + huber(second)) + .5 * nn.functional.mse_loss(first, second)
    if config["pgd"]:
        embeddings = model.backbone.get_input_embeddings()(batch["input_ids"]).detach()
        delta = torch.zeros_like(embeddings, dtype=torch.float32)
        mask = batch["attention_mask"]
        for _ in range(3):
            delta.requires_grad_()
            prediction = model(inputs_embeds=(embeddings.float() + delta).to(embeddings.dtype),
                               attention_mask=mask)
            grad, = torch.autograd.grad(huber(prediction), delta)
            if not torch.isfinite(grad).all() or not torch.any(grad):
                raise RuntimeError("PGD requires a finite nonzero embedding gradient")
            delta = (delta + (.02 / 3) * grad.sign()).clamp(-.02, .02).detach()
            delta *= mask.unsqueeze(-1)
        loss += .5 * huber(model(inputs_embeds=(embeddings.float() + delta).to(embeddings.dtype),
                                 attention_mask=mask))
    return loss


@torch.inference_mode()
def predict(model, tokenizer, config, examples, fallback):
    model.eval()
    collate = Batches(tokenizer, config)
    output, failures = [], 0
    batch_size = config["eval_batch"]
    for start in range(0, len(examples), batch_size):
        batch = {k: v.to(config["device"]) for k, v in collate(examples[start:start + batch_size]).items()}
        if config["method"] == "regression":
            output.extend(model(**batch).float().cpu().numpy())
            continue
        generated = model.generate(**batch, do_sample=False, max_new_tokens=20, use_cache=True,
                                   pad_token_id=tokenizer.pad_token_id)
        answers = tokenizer.batch_decode(generated[:, batch["input_ids"].shape[1]:],
                                         skip_special_tokens=True)
        for answer in answers:
            parsed = parse_generation(answer)
            failures += parsed is None
            output.append(fallback if parsed is None else parsed)
    return np.asarray(output), failures
