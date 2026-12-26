"""Объединяем подтокены в слова на нескольких глубинах энкодера."""
from hashlib import sha256
from itertools import batched

import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModel, AutoTokenizer, BertTokenizerFast
from transformers.utils import cached_file

from .data import ROOT
from .spans import pool, prepare

NAME = "ai-forever/ruRoberta-large"
REVISION = "5192d064ca6ac67c14c40e017ce41612e010f05f"
LAYERS = (6, 10, 14, 18, 21, 24)
BASE_LAYERS = (2, 4, 6, 8, 10, 12)
ENCODERS = {
    "ru": (NAME, REVISION, LAYERS, 1024),
    "bert": ("ai-forever/ruBert-base", "05f37a2ca9e333fd18f30cd0c96c68d274793c69", BASE_LAYERS, 768),
    "mdeberta": ("microsoft/mdeberta-v3-base", "a0484667b22365f84929a935b5e50a51f71f159d", BASE_LAYERS, 768),
    "xlmr": ("FacebookAI/xlm-roberta-large", "c23d21b0620b635a76227c604d44e43a9f0ee389", LAYERS, 1024),
}


def tokenizer(encoder="ru"):
    name, revision, _, _ = ENCODERS[encoder]
    if encoder == "bert":
        # В чекпойнте есть только vocab.txt. Сохраняем регистр имен и названий.
        vocab = cached_file(name, "vocab.txt", revision=revision)
        return BertTokenizerFast(vocab_file=vocab, do_lower_case=False)
    return AutoTokenizer.from_pretrained(name, revision=revision, use_fast=encoder != "mdeberta")


@torch.no_grad()
def extract(inputs, device, encoder="ru", model=None, pad_id=0):
    name, revision, layers_used, _ = ENCODERS[encoder]
    if model is None:
        options = {} if encoder == "mdeberta" else {"add_pooling_layer": False}
        model = AutoModel.from_pretrained(name, revision=revision, **options)
        model.to(device)
    model.eval()

    vectors = [None] * len(inputs)
    order = sorted(range(len(inputs)), key=lambda i: len(inputs[i].ids))
    for ids in batched(order, 32):
        batch = [inputs[i] for i in ids]
        # У XLM-R индекс 0 соответствует началу текста, у ruRoBERTa -- паддингу.
        seq = pad_sequence([torch.tensor(x.ids) for x in batch], batch_first=True, padding_value=pad_id).to(device)
        if seq.size(1) > 512:
            raise ValueError("Разбей длинный отзыв на предложения до обработки")

        layers = model(seq, attention_mask=seq.ne(pad_id), output_hidden_states=True).hidden_states
        spans = [(i, l, r) for i, x in enumerate(batch) for l, r in x.pieces]
        idx = torch.tensor(spans, device=device)
        h = torch.stack([pool(layers[j], idx) for j in layers_used], dim=1).half().cpu()
        for i, values in zip(ids, h.split([len(x.pieces) for x in batch]), strict=True):
            vectors[i] = values
    return vectors


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def inputs(rows, device="cpu", encoder="ru", labeled=False, model=None, tok=None):
    """Кэшируем только замороженные признаки. Для упакованных весов считаем их заново."""
    if tok is None:
        tok = tokenizer(encoder)
    items = [prepare(tok, x.text, x.spans() if labeled else ()) for x in rows]

    if model is not None:
        vectors = extract(items, device, encoder, model, tok.pad_token_id)
    else:
        _, revision, layers, _ = ENCODERS[encoder]
        texts = "\0".join(x.text for x in rows)
        key = sha256((revision + str(layers) + texts).encode()).hexdigest()[:16]
        path = ROOT / "outputs/features" / f"{encoder}-{key}.pt"
        if path.exists():
            vectors = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        else:
            vectors = extract(items, device, encoder, pad_id=tok.pad_token_id)
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(vectors, path)

    for item, vector in zip(items, vectors, strict=True):
        item.vectors = vector
    return {x.id: item for x, item in zip(rows, items, strict=True)}
