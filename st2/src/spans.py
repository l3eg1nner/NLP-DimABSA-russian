"""Разметка BIO и восстановление цитат по offset_mapping."""
import re
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

WORD = re.compile(r"[\u3400-\u9fff\u3040-\u30ff]|[^\W_]+|[^\s]", re.UNICODE)


def tokens(offsets, span):
    left, right = span
    indices = [i for i, (a, b) in enumerate(offsets) if a < b and b > left and a < right]
    if not indices:
        raise ValueError(f"Токенизатор пропустил спан {span}")
    return indices[0], indices[-1] + 1


def encode(tokenizer, text):
    if tokenizer.is_fast:
        encoded = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
        ids, spans = encoded["input_ids"], encoded["offset_mapping"]
    else:
        # Для mDeBERTa беру смещения из SentencePiece. Быстрая конвертация теряет редкие символы.
        pieces = tokenizer._tokenizer.spm.encode(text, out_type="immutable_proto").pieces
        ids = [p.id for p in pieces]
        spans = [(p.begin, p.end) for p in pieces]

    offsets = []
    for a, b in spans:
        # У SentencePiece в начало токена иногда входит пробел.
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        offsets.append((a, b))
    return ids, offsets


@dataclass
class Sentence:
    ids: list[int]
    offsets: list
    pieces: list
    gold: dict
    vectors: torch.Tensor | None = None
    text: str = ""


def prepare(tokenizer, text, spans=()):
    ids, offsets = encode(tokenizer, text)
    # В ukr есть невидимые разделители, которые SentencePiece удаляет.
    words = [m.span() for m in WORD.finditer(text) if m.group() not in ("\u200b", "\ufeff")]
    pieces = []
    for word in words:
        l, r = tokens(offsets, word)
        pieces.append((l + 1, r + 1))  # Перед текстом будет CLS.

    gold = {(tokens(words, a), tokens(words, o)): (v, ar) for a, o, v, ar in spans}
    return Sentence([tokenizer.cls_token_id, *ids, tokenizer.sep_token_id], words, pieces, gold, text=text)


def tags(n, spans):
    y = [0] * n
    for i, j in sorted(spans, key=lambda span: span[0] - span[1]):
        if not any(y[i:j]):
            y[i:j] = [1] + [2] * (j - i - 1)
    return y


def decode(x, probs):
    """Возвращает границы в символах, в токенах и уверенность спана."""
    current = []
    path = probs.argmax(-1).tolist()
    for i, tag in enumerate(path + [0]):
        if current and tag != 2:
            l, r = current[0], current[-1]
            score = float(probs[current, path[l:r + 1]].mean())
            yield (x.offsets[l][0], x.offsets[r][1]), (l, r + 1), score
            current = []
        # I после O трактуем как начало, иначе целое мнение может пропасть.
        if tag in (1, 2):
            current.append(i)


def rotate(vectors, positions):
    # После поворота скалярное произведение зависит от разности позиций границ.
    dim = vectors.size(-1)
    freq = torch.arange(0, dim, 2, device=vectors.device) / dim
    angle = positions[:, None] / 10000**freq
    cos, sin = angle.cos(), angle.sin()
    x, y = vectors[..., ::2], vectors[..., 1::2]
    return torch.stack([x * cos - y * sin, x * sin + y * cos], -1).flatten(-2)


class SpanHead(nn.Module):
    def __init__(self, hidden, dim=64, rotary=False):
        super().__init__()
        self.rotary = rotary
        self.left = nn.Linear(hidden, dim + 1)
        self.right = nn.Linear(hidden, dim + 1)
        self.width = nn.Embedding(16, 1)
        nn.init.zeros_(self.width.weight)

    def forward(self, h):
        """Строит матрицу логитов для всех пар «первое и последнее слово»."""
        a, b = self.left(h), self.right(h)
        q, k = a[..., :-1], b[..., :-1]
        pos = torch.arange(h.size(1), device=h.device)
        if self.rotary:
            q, k = rotate(q, pos), rotate(k, pos)

        scores = q @ k.transpose(1, 2) / q.size(-1)**.5
        length = pos[None, :] - pos[:, None]
        bias = self.width(length.clamp(0, 15)).squeeze(-1)
        return scores + a[..., -1:] + b[..., -1:].transpose(1, 2) + bias


def span_loss(logits, lengths, spans, local=False):
    # За раз решаем две задачи: у положительных логит выше нуля, у остальных ниже.
    # logsumexp сильнее штрафует самые трудные ошибки в каждом предложении.
    positives = torch.zeros(logits.shape, dtype=torch.bool)
    for i, labels in enumerate(spans):
        for l, r in labels:
            positives[i, l, r-1] = True
    positives = positives.to(logits.device)

    index = torch.arange(logits.size(1), device=logits.device)
    valid = (index[None, None, :] < lengths[:, None, None]) & (index[:, None] <= index[None, :])
    pos = (-logits).masked_fill(~positives, -1e4)
    neg = logits.masked_fill(~valid | positives, -1e4)
    loss = sum(torch.logsumexp(F.pad(s.flatten(1), (0, 1)), dim=1).mean() for s in (pos, neg))

    if local:
        # Фиксирую одну верную границу и учу выбирать вторую среди допустимых.
        scores = logits.masked_fill(~valid, -1e4)
        i, l, r = positives.nonzero(as_tuple=True)
        loss += .5 * (F.cross_entropy(scores[i, l, :], r) + F.cross_entropy(scores[i, :, r], l))
    return loss


def candidates(offsets, probs):
    n = len(offsets)
    scores = np.triu(probs[:n, :n])
    for l, r in zip(*np.where(scores > .1)):
        yield (offsets[l][0], offsets[r][1]), (int(l), int(r+1)), float(scores[l, r])


def pool(hidden, spans):
    """Усредняет векторы на отрезках [l, r) через префиксные суммы."""
    batch, left, right = spans.T
    sums = F.pad(hidden.float().cumsum(1), (0, 0, 1, 0))
    return (sums[batch, right] - sums[batch, left]) / (right - left)[:, None]
