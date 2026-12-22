"""Второй проход по словам. Одно и то же мнение может относиться к разным аспектам."""
from collections import defaultdict
from functools import cache

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModel

from .features import NAME, REVISION, extract, tokenizer
from .metrics import clip
from .spans import decode, pool, prepare, tags


@cache
def marker_encoder():
    # Первая загрузка энкодера не должна менять случайные маски обучаемой головы.
    with torch.random.fork_rng(devices=[]):
        return tokenizer(), AutoModel.from_pretrained(NAME, revision=REVISION, add_pooling_layer=False)


@cache
def marked(text, left, right):
    """Повторно кодирует текст с выделенным в скобках аспектом."""
    tok, encoder = marker_encoder()
    row = prepare(tok, text[:left] + "[" + text[left:right] + "]" + text[right:])

    # Скобки остаются во входе энкодера. В BIO-разметке нужны только исходные слова.
    for bracket in (left, right + 1):
        i = row.offsets.index((bracket, bracket + 1))
        del row.offsets[i], row.pieces[i]
    row.vectors = extract([row], "cpu", model=encoder)[0]
    return row


def logits(model, h, batch, aspects):
    indices = torch.tensor(aspects, device=h.device)
    if model.variant == "marked":
        items = []
        for i, l, r in aspects:
            x = batch[i]
            items.append(marked(x.text, x.offsets[l][0], x.offsets[r-1][1]))
        words = model.words(items)
    else:
        words = h[indices[:, 0]]

    context = pool(h, indices)[:, None, :].expand_as(words)
    pos = torch.arange(words.size(1), device=h.device)
    left = (indices[:, 1, None] - pos).clamp_min(0)
    right = (pos - indices[:, 2, None] + 1).clamp_min(0)
    distance = torch.stack([left, right], -1).float().log1p()
    return model.opinion(torch.cat([words, context, words * context, distance], dim=-1))


def loss(model, h, batch):
    a_logits = model.aspect(h)
    a_labels, o_labels, aspects, pairs, values = [], [], [], [], []
    for i, x in enumerate(batch):
        n = len(x.offsets)
        grouped = defaultdict(list)
        for (a, o), va in x.gold.items():
            grouped[a].append(o)
            pairs.append((i, a, o))
            values.append(va)

        y = torch.tensor(tags(n, grouped))
        a_labels.append(y)

        if model.training and model.variant == "jitter":
            # Пропускаем крайнее слово или захватываем соседнее. Мнение остается прежним.
            for (l, r), opinions in list(grouped.items()):
                choices = [(l, r-1)] if r-l > 1 else [(l, r+1), (l-1, r)]
                for a, b in choices:
                    if 0 <= a < b <= n and (a, b) not in grouped:
                        grouped[a, b] = opinions
                        break

        if model.training and model.variant in ("noise", "jitter") and (y == 0).any():
            # Ложный аспект, который сама модель считает наиболее правдоподобным.
            scores = a_logits[i, :n].detach().softmax(-1)[:, 1]
            j = scores.masked_fill(y.to(h.device) != 0, -1).argmax().item()
            grouped[j, j + 1] = []

        for a, opinions in grouped.items():
            aspects.append((i, *a))
            o_labels.append(torch.tensor(tags(n, opinions)))

    def ce(scores, labels):
        targets = pad_sequence(labels, batch_first=True, padding_value=-100).to(h.device)
        return F.cross_entropy(scores.transpose(1, 2), targets)

    result = ce(a_logits, a_labels) + ce(logits(model, h, batch, aspects), o_labels)
    _, va = model.relations(h, pairs)
    return result + .5 * F.mse_loss(va, (torch.tensor(values, device=h.device) - 5) / 4)


def predict(model, h, rows, batch):
    result = [[] for _ in rows]
    probs = model.aspect(h).softmax(-1).cpu().numpy()
    aspects, quotes = [], []
    for i, x in enumerate(batch):
        for (l, r), a, p in decode(x, probs[i, :len(x.offsets)]):
            aspects.append((i, *a))
            quotes.append((rows[i].text[l:r], p))
    if not aspects:
        return result

    opinions = logits(model, h, batch, aspects).softmax(-1).cpu().numpy()
    pairs, info = [], []
    for (i, l, r), (a, p), scores in zip(aspects, quotes, opinions):
        x = batch[i]
        for (u, v), o, q in decode(x, scores[:len(x.offsets)]):
            pairs.append((i, (l, r), o))
            info.append((i, a, rows[i].text[u:v], p * q))

    if pairs:
        _, va = model.relations(h, pairs)
        for (i, a, o, prob), (v, ar) in zip(info, (4 * va + 5).tolist()):
            result[i].append((a, o, clip(v), clip(ar), prob))
    return result
