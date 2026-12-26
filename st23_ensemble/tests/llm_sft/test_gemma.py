"""Gemma3: loss, LoRA and resumption of training on a tiny model (CPU); prompt and mask with the real tokenizer."""
from contextlib import nullcontext

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
from llm_sft import checkpoint as ckpt
from llm_sft import prompting as P
from llm_sft import train as T
from llm_sft.config import MODELS, RunConfig, select_profile
from llm_sft.data import eval_records, train_records
from test_prompting import load_tok
from test_train_resume import ROOT, config, examples, max_diff, run, with_lora_b  # noqa: F401

GEMMA = "gemma-3-27b"


def tiny_gemma_base(vocab_size=97, hidden_size=32):
    from transformers import Gemma3Config, Gemma3ForConditionalGeneration
    torch.manual_seed(123)
    text = dict(model_type="gemma3_text", vocab_size=vocab_size, hidden_size=hidden_size, intermediate_size=2 * hidden_size,
                head_dim=8, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, sliding_window=1024,
                layer_types=["sliding_attention", "full_attention"], query_pre_attn_scalar=8)
    vision = dict(model_type="siglip_vision_model", hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                  num_attention_heads=2, image_size=28, patch_size=14)
    return Gemma3ForConditionalGeneration(Gemma3Config(text_config=text, vision_config=vision, mm_tokens_per_image=4,
                                                       image_token_index=10)).float()


def tiny_gemma(cfg):
    model = T.add_lora(tiny_gemma_base(), cfg)
    T.check_lora_modules(model)
    return model


def gemma_config(**kw):
    return config(model_key=GEMMA, **kw)


def grads(model):
    return {n: p.grad.clone() for n, p in ckpt.trainable(model).items()}


# ---------- Loss ----------
def test_gemma_forward_ignores_num_items_and_own_loss_does_not(examples):  # noqa: F811
    cfg = gemma_config()
    assert cfg.model["own_loss"] and not RunConfig().model["own_loss"]
    with pytest.raises(RuntimeError, match="num_items_in_batch"):  # this is why the loss is computed by our own code
        T.check_loss_scaling(with_lora_b(tiny_gemma(cfg)), examples[0], 11, "cpu", nullcontext)
    T.check_loss_scaling(with_lora_b(tiny_gemma(cfg)), examples[0], 11, "cpu", nullcontext, own_loss=True)


def test_own_loss_equals_model_loss(examples):  # noqa: F811
    """One batch as a whole: the mean over target tokens computed by the Gemma3 forward, and its gradient."""
    model = with_lora_b(tiny_gemma(gemma_config()))
    batch = examples[:8]
    ours = T.backward_batch(model, batch, 8, 11, "cpu", nullcontext, own_loss=True)
    got = grads(model)
    model.zero_grad()
    loss = model(**T.collate(batch, 11, "cpu"), use_cache=False).loss
    loss.backward()
    assert ours == pytest.approx(float(loss), rel=1e-5)
    assert max_diff(got, grads(model)) < 1e-5
    # Splitting into parts changes neither the loss nor the gradient, although the parts have different numbers of target tokens.
    model.zero_grad()
    assert T.backward_batch(model, batch, 3, 11, "cpu", nullcontext, own_loss=True) == pytest.approx(ours, rel=1e-5)
    assert max_diff(got, grads(model)) < 1e-5


def test_token_type_ids_are_not_needed(examples):  # noqa: F811
    """Without images token_type_ids are zeros. In training mode the forward does not require them, the result is the same."""
    model = tiny_gemma(gemma_config()).train()
    batch = T.collate(examples[:4], 11, "cpu")
    batch.pop("labels")
    a = model(**batch, use_cache=False).logits
    b = model(**batch, token_type_ids=torch.zeros_like(batch["input_ids"]), use_cache=False).logits
    mask = batch["attention_mask"].bool()
    assert torch.equal(a[mask], b[mask])


# ---------- Training ----------
def test_gemma_resume_with_other_physical_batch(examples, tmp_path):  # noqa: F811
    cfg = gemma_config()
    start = {n: p.detach().clone() for n, p in ckpt.trainable(tiny_gemma(cfg)).items()}
    _, want = run(cfg, examples, tmp_path / "a", 8, model=tiny_gemma(cfg))
    run(cfg, examples, tmp_path / "b", 2, model=tiny_gemma(cfg), stop_after=4)
    res, got = run(cfg, examples, tmp_path / "b", 4, model=tiny_gemma(cfg), resume_from=ckpt.fetch_latest(tmp_path / "b", None))
    assert res["step"] == 9 and max_diff(want, got) < 1e-3 * max_diff(start, want)


def test_gemma_lora_modules_and_adapter_names(tmp_path):
    from safetensors.torch import load_file
    cfg = gemma_config()
    model = with_lora_b(tiny_gemma(cfg))
    assert any("vision_tower" in n for n, _ in model.named_parameters())
    assert not any("vision" in n for n in ckpt.trainable(model))
    tensors = load_file(str(T.save_adapter(model, tmp_path / "adapter", cfg, {"identity": {}}) / "adapter_model.safetensors"))
    assert len(tensors) == 2 * 7 * 2
    assert all(T.ADAPTER_KEY.fullmatch(k) for k in tensors)  # vLLM maps such names to language_model.model.layers.…


def test_lora_parameter_count():
    """lora_params in the configuration: the sum of (input + output) * 64 over the seven layers of every block."""
    hidden, heads, kv, ffn = 5376, 32 * 128, 16 * 128, 21504
    sizes = (hidden + heads) * 2 + (hidden + kv) * 2 + (hidden + ffn) * 3
    assert MODELS[GEMMA]["lora_params"] == 62 * 64 * sizes


# ---------- Prompt ----------
def test_gemma_prompt_and_mask(official):
    cfg = RunConfig(model_key=GEMMA, external_dir=str(ROOT.parent / "external"), data_mode="train_only", eval_splits=["dev", "test"])
    tok, get_prompt = load_tok(cfg), P.load_get_prompt(cfg.helper_path)
    start, end = tok.convert_tokens_to_ids(["<start_of_turn>", "<end_of_turn>"])
    assert (tok.bos_token_id, tok.eos_token_id, tok.pad_token_id) == (2, end, 0) and end == 106
    records, longest = train_records(cfg), 0
    for r in records:
        e = P.encode_example(r, cfg, tok, get_prompt)
        ids = e.input_ids
        longest = max(longest, len(ids))
        assert ids[:2] == (tok.bos_token_id, start) and ids.count(tok.bos_token_id) == 1
        assert ids.count(start) == ids.count(end) == 2 and ids[-1] == end
        assert tok.decode(ids[e.prompt_len:]) == P.label_text(r, 2) + "<end_of_turn>"  # only the answer contributes to the loss
        assert tok.decode(ids[:e.prompt_len]).endswith("<end_of_turn>\n<start_of_turn>model\n")
        assert tuple(P.encode_prompt(r, cfg, tok, get_prompt)) == ids[:e.prompt_len]
    assert longest < 700
    for split in cfg.eval_splits:  # there is room for the answer
        assert max(len(P.encode_prompt(r, cfg, tok, get_prompt)) for r in eval_records(cfg, split)) + 256 < cfg.max_model_len


# ---------- GPUs ----------
def test_gemma_profiles():
    cfg = RunConfig(model_key=GEMMA)
    for name, gib, want, batch in (("NVIDIA RTX PRO 6000 Blackwell Server Edition", 95.6, "96gb", 8),
                                   ("NVIDIA A100-SXM4-80GB", 80.0, "80gb", 8), ("NVIDIA A100-SXM4-40GB", 40.0, "40gb", 4)):
        p = select_profile(name, gib, cfg)
        assert (p.name, p.physical_batch) == (want, batch) and p == select_profile(name, gib)
    for gib in (22.0, 22.5):  # L4 in Colab reports about 22 GiB; the verified profile needs no flags
        p = select_profile("NVIDIA L4", gib, cfg)
        assert (p.name, p.physical_batch, p.vllm_memory_utilization, p.vllm_max_num_seqs, p.vllm_enforce_eager,
                p.vllm_max_num_batched_tokens) == ("24gb-gemma", 1, 0.98, 32, True, 8192)
    with pytest.raises(RuntimeError, match="T4 is not supported.*bf16"):
        select_profile("Tesla T4", 15.0, cfg)
    with pytest.raises(RuntimeError, match="is not enough, at least 21.5"):
        select_profile("NVIDIA A10G", 20.0, cfg)
    assert select_profile("NVIDIA L4", 22.5, RunConfig()).name == "24gb"  # Mistral on L4 as in experiment 02
