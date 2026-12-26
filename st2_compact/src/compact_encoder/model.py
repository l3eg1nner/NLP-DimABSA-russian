"""Shared word features for aspects, opinions, links and V/A scores."""
from itertools import batched, product

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

from . import conditional, spans
from .metrics import clip
from .spans import pool, tags, tokens

ENGLISH = ("layereng", "mixedeng", "botheng")
LAYER_DROPOUT = ("layerdrop", "combined", "mixed", *ENGLISH)
ROTARY = (*LAYER_DROPOUT, "rope", "bert", "xlmr", "mdeberta", "rope_boundary", "local")
MULTILINGUAL = (*ROTARY, "multi", "boundary")
RECURRENT = ("lstm_mse", "lstm_mse_ema", "lstm_distance", "lstm", *MULTILINGUAL)


def between(h, a, o):
    # Spans are often separated by a comma or "but". Adjacent and overlapping spans get zero.
    left = torch.minimum(a[:, 2], o[:, 2])
    right = torch.maximum(a[:, 1], o[:, 1])
    start = left.clamp_max(h.size(1) - 1)
    gap = torch.stack([a[:, 0], start, torch.maximum(start + 1, right)], dim=1)
    context = pool(h, gap) * (right > left)[:, None]
    length = (right - left).clamp_min(0).float().log1p()
    order = (a[:, 1] < o[:, 1]).float()
    return context, torch.stack([length, order], dim=1)


class Joint(nn.Module):
    def __init__(self, variant, width=1024):
        super().__init__()
        self.variant = variant
        self.conditional = variant in ("conditional", "marked", "noise", "jitter")
        self.recurrent = variant in RECURRENT
        self.distance_loss = self.recurrent and variant not in ("lstm_mse", "lstm_mse_ema")
        self.spans = variant == "span" or self.recurrent
        self.mixed = variant in ("mixed", "mixedeng")

        self.mix = nn.Parameter(torch.zeros(3, 6) if self.mixed else torch.zeros(6))
        hidden = 192
        self.drop = nn.Dropout(.25 if self.recurrent else .30)
        self.proj = nn.Linear(width, hidden)
        if self.recurrent:
            self.context = nn.LSTM(hidden, hidden // 2, bidirectional=True, batch_first=True)
        else:
            self.context = nn.Conv1d(hidden, hidden, 3, padding=1)

        self.aspect = nn.Linear(hidden, 3)
        if self.conditional:
            self.opinion = nn.Sequential(nn.Linear(3 * hidden + 2, 128), nn.GELU(), nn.Linear(128, 3))
        else:
            self.opinion = nn.Linear(hidden, 3)

        self.va = nn.Linear(2 * hidden, 2)
        if self.spans:
            rotary = variant in ROTARY
            self.a_span = spans.SpanHead(hidden, rotary=rotary)
            self.o_span = spans.SpanHead(hidden, rotary=rotary)
        self.norm = nn.LayerNorm(hidden)
        if not self.conditional:
            self.link = nn.Sequential(nn.Linear(3 * hidden + 2, 128), nn.GELU(),
                                      nn.Dropout(.2), nn.Linear(128, 1))

        self.boundaries = nn.Linear(hidden, 4) if variant in ("boundary", "rope_boundary") else None

        if self.mixed:
            # The shared part is initialised exactly as in the RoPE model with the same seed.
            self.proj = nn.ModuleList(nn.Linear(width, hidden) for _ in range(3))
            self.reduce = nn.Linear(3 * hidden, hidden)

    def project(self, batch):
        """Normalises the features and mixes six encoder layers."""
        features = torch.cat([x.vectors for x in batch]).to(self.mix.device).float()
        features = F.layer_norm(features, (features.size(-1),))

        weights = self.mix
        if self.training and self.variant in LAYER_DROPOUT:
            # One mask per batch. If all layers are masked, softmax gives equal weights.
            weights = weights.masked_fill(torch.rand_like(weights) < self.drop.p, -1e3)

        if self.mixed:
            # Three word representations are merged before the single BiLSTM.
            parts = []
            for w, proj in zip(weights.softmax(1), self.proj, strict=True):
                mixed = (features * w[None, :, None]).sum(1)
                parts.append(F.gelu(proj(self.drop(mixed))))
            return F.gelu(self.reduce(self.drop(torch.cat(parts, dim=-1))))

        mixed = (features * weights.softmax(0)[None, :, None]).sum(1)
        if self.training and self.variant in ("combined", "botheng"):
            # One mask for all features of a word.
            mixed = mixed * F.dropout(mixed.new_ones((len(mixed), 1)), p=.1)
        return F.gelu(self.proj(self.drop(mixed)))

    def words(self, batch):
        vectors = self.project(batch)
        lengths = [len(x.pieces) for x in batch]
        x = pad_sequence(vectors.split(lengths), batch_first=True)
        if self.recurrent:
            # The backward direction must start from the last word, not from padding.
            packed = pack_padded_sequence(self.drop(x), lengths, batch_first=True,
                                          enforce_sorted=False)
            output, _ = self.context(packed)
            ctx, _ = pad_packed_sequence(output, batch_first=True)
        else:
            ctx = F.gelu(self.context(self.drop(x).transpose(1, 2)).transpose(1, 2))
        return self.drop(self.norm(x + ctx))

    def relations(self, h, pairs):
        """Predicts V/A and, for the joint model, the link logit."""
        a = torch.tensor([(i, *a) for i, a, _ in pairs], device=h.device)
        o = torch.tensor([(i, *o) for i, _, o in pairs], device=h.device)
        if not self.conditional:
            gap, distance = between(h, a, o)
        quotes = torch.cat([pool(h, a), pool(h, o)], dim=1)
        if self.conditional:
            return None, self.va(quotes)
        logits = self.link(torch.cat([quotes, gap, distance], dim=1))
        return logits[:, 0], self.va(quotes)

    def loss(self, batch):
        """Computes the V/A loss for gold pairs only."""
        h = self.words(batch)
        if self.conditional:
            return conditional.loss(self, h, batch)

        labels, candidates, targets = [], [], []
        for i, x in enumerate(batch):
            aspects = dict.fromkeys(a for a, o in x.gold)
            opinions = dict.fromkeys(o for a, o in x.gold)
            n = len(x.offsets)
            labels.append(torch.tensor([tags(n, aspects), tags(n, opinions)]).T)
            for a, o in product(aspects, opinions):
                candidates.append((i, a, o))
                targets.append(x.gold.get((a, o), (0., 0.)))

        y = pad_sequence(labels, batch_first=True, padding_value=-100).to(h.device)
        loss = F.cross_entropy(self.aspect(h).transpose(1, 2), y[:, :, 0])
        loss += F.cross_entropy(self.opinion(h).transpose(1, 2), y[:, :, 1])

        if self.spans:
            lengths = torch.tensor([len(x.offsets) for x in batch], device=h.device)
            for head, j in [(self.a_span, 0), (self.o_span, 1)]:
                gold = [{s[j] for s in x.gold} for x in batch]
                loss += .15 * spans.span_loss(head(h), lengths, gold, self.variant == "local")

        if self.boundaries is not None:
            # Start and end of each span get separate signals, even if the other boundary is wrong.
            edges = h.new_zeros(len(batch), h.size(1), 4)
            for i, x in enumerate(batch):
                for a, o in x.gold:
                    edges[i, a[0], 0] = edges[i, a[1]-1, 1] = 1
                    edges[i, o[0], 2] = edges[i, o[1]-1, 3] = 1
            mask = y[:, :, 0] != -100
            loss += F.binary_cross_entropy_with_logits(self.boundaries(h)[mask], edges[mask])

        link, va = self.relations(h, candidates)
        target = torch.tensor(targets, device=h.device)
        matched = target[:, 0] > 0
        loss += .4 * F.binary_cross_entropy_with_logits(link, matched.float())

        ratings = (target[matched] - 5) / 4
        if self.distance_loss:
            # On the [-1, 1] scale the diagonal of the V/A square is sqrt(8).
            loss += .5 * torch.linalg.vector_norm(va[matched] - ratings, dim=1).mean() / 8**.5
        else:
            loss += .5 * F.mse_loss(va[matched], ratings)
        return loss


def find_spans(head, h, batch, use_spans):
    if use_spans:
        probs = head(h).sigmoid().cpu().numpy()
        return [list(spans.candidates(x.offsets, p)) for x, p in zip(batch, probs)]
    probs = head(h).softmax(-1).cpu().numpy()
    return [list(spans.decode(x, p[:len(x.offsets)])) for x, p in zip(batch, probs)]


@torch.inference_mode()
def predict(model, rows, data, diagnostic=False):
    answers, detected = [], []
    for group, batch in zip(batched(rows, 32), batched(data, 32), strict=True):
        h = model.words(batch)
        if model.conditional:
            answers.extend(conditional.predict(model, h, group, batch))
            continue

        a_head = model.a_span if model.spans else model.aspect
        o_head = model.o_span if model.spans else model.opinion
        aspects = find_spans(a_head, h, batch, model.spans)
        opinions = find_spans(o_head, h, batch, model.spans)

        pairs, info = [], []
        for i, row in enumerate(group):
            found = aspects[i]
            if diagnostic:
                # Opinion quality with gold aspects is measured in experiment 01 only.
                detected.append([row.text[l:r] for (l, r), _, p in found if not model.spans or p >= .5])
                gold = dict.fromkeys(a for a, *_ in row.spans())
                found = [(s, tokens(batch[i].offsets, s), 1.) for s in gold]

            answer = []
            answers.append(answer)
            for ((l, r), a, p), ((u, v), o, q) in product(found, opinions[i]):
                pairs.append((i, a, o))
                info.append((answer, row.text[l:r], row.text[u:v], p, q))

        if not pairs:
            continue
        link, va = model.relations(h, pairs)
        for record, prob, (v, ar) in zip(info, link.sigmoid().tolist(), (va * 4 + 5).tolist()):
            answer, a, o, p, q = record
            if diagnostic and (prob < .5 or (model.spans and q < .5)):
                continue
            parts = (p, q, prob) if model.recurrent else ()
            answer.append((a, o, clip(v), clip(ar), p * q * prob, *parts))

    return {"aspects": detected, "oracle": answers} if diagnostic else answers
