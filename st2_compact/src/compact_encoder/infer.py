"""Хранение весов ruRoBERTa и предсказание по текстам без доступа к датасету."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

from .data import LANGS, Example
from .features import NAME, REVISION, inputs, tokenizer
from .model import Joint, predict
from .validation import decode

INT4_GROUPS = {"int4": 64, "int4_32": 32, "int4_16": 16}


def pack(w, precision):
    """Квантует матрицы весов, сохраняя смещения и LayerNorm в FP32."""
    if precision == "fp32" or w.ndim != 2:
        return w
    if precision == "int8":
        scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127
        return (w / scale).round().to(torch.int8), scale
    if precision not in INT4_GROUPS:
        raise ValueError(precision)

    # Масштаб на группу храню в FP16, два кода со сдвигом на 7 в одном байте.
    groups = w.reshape(w.size(0), -1, INT4_GROUPS[precision])
    scale = (groups.abs().amax(dim=2) / 7).clamp_min(2**-24).half()
    codes = (groups / scale.float().unsqueeze(2)).round().clamp(-7, 7) + 7
    codes = codes.reshape_as(w).to(torch.uint8)
    return codes[:, ::2] | (codes[:, 1::2] << 4), scale


def restore(value):
    if not isinstance(value, tuple):
        return value
    codes, scale = value
    if codes.dtype == torch.int8:
        return codes.float() * scale
    pairs = torch.stack([codes & 15, codes >> 4], dim=2)
    groups = pairs.reshape(*scale.shape, -1).float() - 7
    return (groups * scale.float().unsqueeze(2)).flatten(1)


def encoder(precision):
    model = AutoModel.from_pretrained(NAME, revision=REVISION, add_pooling_layer=False).eval()
    # Для оценки и записи в файл использую одни и те же округленные веса.
    weights = {}
    for key, w in model.state_dict().items():
        weights[key] = pack(w, precision)
        if isinstance(weights[key], tuple):
            w.copy_(restore(weights[key]))
    return model, {"encoder": weights, "precision": precision}


def export(folder, model, state, head, params, shifts, shifts_v):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    model.config.save_pretrained(folder)
    tokenizer().save_pretrained(folder)

    # Обе BIO-головы нужны только при обучении. В ответ идут границы из матриц спанов.
    weights = {k: w for k, w in head.state_dict().items() if not k.startswith(("aspect.", "opinion."))}
    torch.save({**state, "head": weights, "variant": head.variant, "params": params,
                "shifts": shifts, "shifts_v": shifts_v}, folder / "model.pt")


class Extractor:
    def __init__(self, folder):
        folder = Path(folder)
        state = torch.load(folder / "model.pt", weights_only=True, map_location="cpu", mmap=True)
        self.tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        cfg = AutoConfig.from_pretrained(folder, local_files_only=True)
        self.model = AutoModel.from_config(cfg, add_pooling_layer=False).eval()

        # Распаковываю матрицы по одной, чтобы не держать вторую копию энкодера в FP32.
        for key, tensor in self.model.state_dict().items():
            tensor.copy_(restore(state["encoder"][key]))

        # В первом экспорте layereng еще не было поля variant.
        self.head = Joint(state.get("variant", "layereng")).eval()
        self.head.aspect = self.head.opinion = None
        self.head.load_state_dict(state["head"])
        self.params = state["params"]
        self.shifts = state["shifts"]
        self.shifts_v = state["shifts_v"]

    def __call__(self, texts, lang="rus"):
        """Возвращает список четверок (аспект, мнение, V, A) для каждого текста."""
        if isinstance(texts, str):
            raise TypeError("Передай список предложений")
        texts = list(texts)
        rows = [Example(str(i), x, []) for i, x in enumerate(texts) if x.strip(" \t\n\r\u200b\ufeff")]
        answers = [[] for _ in texts]

        if rows:
            data = inputs(rows, model=self.model, tok=self.tok)
            pairs = predict(self.head, rows, data.values())
            result = decode(rows, pairs, self.params, self.shifts[lang], self.shifts_v[lang])
            for x, pred in zip(rows, result, strict=True):
                answers[int(x.id)] = pred
        return answers


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("texts", nargs="+")
    parser.add_argument("--lang", choices=LANGS, default="rus")
    args = parser.parse_args()
    print(json.dumps(Extractor(args.folder)(args.texts, args.lang), ensure_ascii=False))
