"""Invariants of the data, training, weight packing and saved predictions."""
import json
from dataclasses import replace
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from compact_encoder.data import (
    EXCLUDED,
    LANGS,
    SEED,
    Example,
    english,
    folds,
    groups,
    inner_split,
    load,
    locate,
    normalize,
    read,
)
from compact_encoder.final import VARIANT, choose
from compact_encoder.infer import INT4_GROUPS, Extractor, pack, restore
from compact_encoder.metrics import adjust, calibration, score, select, unique
from compact_encoder.model import RECURRENT, Joint, between
from compact_encoder.recompute import PREDICTIONS, prediction_file
from compact_encoder.spans import Sentence, pool, rotate, span_loss
from compact_encoder.train import OUTPUT_DIR, PATIENCE, SEEDS, forward, target_loss
from compact_encoder.validation import (
    calibrate,
    check_split,
    decode,
    features,
    suppress,
)


class Checks(TestCase):
    def test_duplicates(self):
        rows = [Example(str(i), x, []) for i, x in zip(["1:1", "2:1", "2:2", "3:1"],
                                                        ["Вс\u0451!", "ВСЕ", "Суп", "Суп."])]
        self.assertEqual(len(set(groups(rows))), 1)

    def test_offsets(self):
        text = "Зал оказался тесным, а второй зал просторный."
        a, o = locate(text, "зал", "тесным")
        self.assertEqual(a, (0, 3))
        self.assertEqual(text[slice(*o)], "тесным")

    def test_partitions(self):
        rows = load()
        self.assertEqual((len(rows), sum(len(x.pairs) for x in rows)), (1239, 2486))
        ids = folds(rows)
        self.assertEqual(ids, folds(rows))
        for i in range(5):
            valid = [x for x in rows if ids[x.id] == i]
            fit, stop = inner_split([x for x in rows if ids[x.id] != i])
            for key in (lambda x: x.review, lambda x: normalize(x.text)):
                parts = [{key(x) for x in part} for part in (fit, stop, valid)]
                self.assertEqual(sum(map(len, parts)), len(set.union(*parts)))

    def test_translations(self):
        train = load()
        ids = folds(train)
        held = [x for lang in LANGS for s in ("dev", "test") for x in load(lang, s)]
        texts = {normalize(x.text) for x in held}
        self.assertFalse(set(ids) & {x.id for x in held})
        self.assertFalse({x.review for x in train} & {x.review for x in held})
        grouped = {x.id: g for x, g in zip(train, groups(train), strict=True)}
        seen = {}
        for lang in LANGS:
            rows = load(lang)
            self.assertEqual({x.id for x in rows}, set(ids))
            for x in rows:
                if (lang, x.id) in EXCLUDED:
                    continue
                text = normalize(x.text)
                self.assertNotIn(text, texts)
                self.assertEqual(seen.setdefault(text, grouped[x.id]), grouped[x.id])

    def test_english(self):
        rows = english()
        self.assertEqual(len(rows), len({normalize(x.text) for x in rows}))
        other = [x for lang in LANGS for s in ("train", "dev", "test") for x in load(lang, s)]
        self.assertTrue({x.id for x in rows}.isdisjoint(x.id for x in other))
        self.assertTrue({normalize(x.text) for x in rows}.isdisjoint(normalize(x.text) for x in other))

    def test_no_labels_during_inference(self):
        row = load()[0]
        item = Sentence([], [], [], {"gold": 1})
        with patch("compact_encoder.train.predict") as predict:
            forward(None, [row], {row.id: item})
        _, rows, items = predict.call_args.args
        self.assertEqual(rows[0], replace(row, pairs=[]))
        self.assertEqual(items[0].gold, {})
        self.assertTrue(item.gold)

    def test_relative_position(self):
        torch.manual_seed(SEED)
        q, k = torch.randn(2, 1, 4, 8)
        pos = torch.arange(4)
        scores = rotate(q, pos) @ rotate(k, pos).transpose(-1, -2)
        shifted = rotate(q, pos + 7) @ rotate(k, pos + 7).transpose(-1, -2)
        torch.testing.assert_close(scores, shifted)
        torch.testing.assert_close(rotate(q, pos).norm(dim=-1), q.norm(dim=-1))

    def test_between(self):
        # Adjacent and nested spans have no gap, including at the end of a sentence.
        h = torch.arange(5).view(1, 5, 1)
        a = torch.tensor([[0, 0, 1], [0, 3, 5], [0, 4, 5], [0, 4, 5]])
        o = torch.tensor([[0, 1, 2], [0, 4, 5], [0, 4, 5], [0, 0, 1]])
        context, distance = between(h, a, o)
        self.assertEqual(context[:, 0].tolist(), [0., 0., 0., 2.])
        self.assertEqual(distance[:, 1].tolist(), [1., 1., 0., 0.])

    def test_pool_and_padding(self):
        x = torch.arange(5).view(1, 5, 1)
        self.assertEqual(pool(x, torch.tensor([[0, 1, 4]])).item(), 2)
        logits = torch.zeros(1, 3, 3, requires_grad=True)
        span_loss(logits, torch.tensor([2]), [{(0, 2)}]).backward()
        self.assertEqual(logits.grad[0, 1, 0], 0)
        self.assertEqual(logits.grad[:, :, 2].abs().sum(), 0)
        self.assertLess(logits.grad[0, 0, 1], 0)

    def test_local_loss(self):
        logits = torch.zeros(1, 4, 4, requires_grad=True)
        lengths = torch.tensor([3])
        gold = [{(0, 2)}]
        extra = span_loss(logits, lengths, gold, local=True) - span_loss(logits, lengths, gold)
        self.assertAlmostEqual(extra.item(), .5 * (np.log(3) + np.log(2)), places=6)
        extra.backward()
        self.assertLess(logits.grad[0, 0, 1], 0)
        self.assertEqual(logits.grad[0, 1, 2], 0)
        self.assertEqual(logits.grad[0, 0, 3], 0)

    def test_gold_and_duplicates(self):
        for split, expected in (("dev", 1.), ("train", .9976)):
            rows = load(split=split)
            self.assertAlmostEqual(score(rows, [x.pairs for x in rows])["cf1"], expected, places=4)

    def test_overlapping_opinions(self):
        row = Example("1", "Суп очень вкусный и горячий", [])
        first = ("Суп", "очень вкусный", 7, 6)
        second = ("Суп", "горячий", 7, 6)
        duplicate = ("Суп", "вкусный", 8, 7)
        self.assertEqual(suppress(row, [first, duplicate, second]), [first, second])
        self.assertEqual(suppress(row, [("Суп", "Суп очень вкусный", 8, 7)]), [])

    def test_shift(self):
        rows = [Example(str(i), "Суп вкусный", [("Суп", "вкусный", 8, 6)]) for i in range(3)]
        pred = [[("Суп", "вкусный", 8, 7)]] * 3
        self.assertEqual(calibration(rows, pred), (0., 1.))
        opposite = [[("Суп", "вкусный", 7, 7)]] * 3
        self.assertEqual(calibration(rows, opposite), (-1., 1.))
        self.assertEqual(calibration(rows[:1], pred[:1]), (0., 0.))
        self.assertEqual(calibration(rows, [[], [], []]), (0., 0.))

    def test_duplicate_keeps_its_scores(self):
        items = [("Суп", "холодный", 3, 5, .2, .5, .8, .5), ("суп", "холодный", 2, 5, .8, 1., .8, 1.)]
        self.assertEqual(unique(items), [items[1]])
        self.assertEqual(adjust(select([items], .9), shift=7), [[("суп", "холодный", 2, 1)]])

    def test_shifts_only_change_ratings(self):
        items = [[("чай", "горячий", 8.5, 2., .9), ("чай", "горький", 3., 6., .2)]]
        shifted = adjust(select(items, .3), shift=2, shift_v=-1)
        self.assertEqual(shifted, [[("чай", "горячий", 9., 1.)]])

    def test_va_loss(self):
        # If the network predicts the centre, the normalised error is 1 for V and 0 for A.
        x = Sentence([], [(0, 3), (4, 8)], [(1, 2), (2, 3)],
                     {((0, 1), (1, 2)): (9., 5.)}, torch.zeros(2, 6, 8))
        losses = []
        for name in ("lstm_mse", "lstm_distance"):
            torch.manual_seed(SEED)
            net = Joint(name, width=8).eval()
            torch.nn.init.zeros_(net.va.weight)
            torch.nn.init.zeros_(net.va.bias)
            losses.append(net.loss([x]).item())
        self.assertAlmostEqual(losses[0] - losses[1], .5 * (.5 - 1 / 8**.5), places=5)

    def test_boundaries(self):
        # "суп очень вкусный" (very tasty soup): aspect start and end coincide, opinion ones differ.
        x = Sentence([], [(0, 3), (4, 9), (10, 17)], [(1, 2), (2, 3), (3, 4)],
                     {((0, 1), (1, 3)): (7., 6.)}, torch.zeros(3, 6, 8))
        net = Joint("rope_boundary", width=8).eval()
        logits = torch.zeros(1, 3, 4, requires_grad=True)
        with patch.object(net.boundaries, "forward", return_value=logits):
            net.loss([x]).backward()
        self.assertEqual((logits.grad[0] < 0).int().tolist(),
                         [[1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])

    def test_int4(self):
        w = torch.linspace(-1, 1, 256).reshape(2, 128)
        w[0, :64] = 0.
        w[1, 64:] *= .001
        for mode, size in INT4_GROUPS.items():
            codes, scale = pack(w, mode)
            self.assertEqual(codes.nbytes, w.numel() // 2)
            self.assertEqual(scale.numel(), w.numel() // size)
            restored = restore((codes, scale))
            error = (restored - w).abs().reshape(*scale.shape, size).amax(2)
            self.assertTrue((error <= scale.float() * .501 + 1e-8).all())
            self.assertTrue(torch.equal(restored[0, :64], w[0, :64]))

    def test_logits(self):
        pair = ("Суп", "холодный", 3, 5, 0., 0., .5, 1.)
        x = next(features("Суп холодный", [pair], detailed=True, logits=True))
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(x[0], pair[4])
        self.assertAlmostEqual(x[1], -x[3])
        self.assertEqual(x[2], 0.)

    def test_low_confidence(self):
        row = Example("1", "Суп холодный", [])
        pair = ("Суп", "холодный", 3, 5, .125, .5, .5, .5)
        params = {"weights": [0.] * 10, "bias": -2., "threshold": .30, "detailed": True, "logits": True}
        for keep, answer in [(True, [pair[:4]]), (False, [])]:
            params["keep_one"] = keep
            self.assertEqual(decode([row], [[pair]], params), [answer])
        params["bias"] = 2.
        self.assertEqual(decode([row], [[pair]], params), [[pair[:4]]])

    def test_selection(self):
        table = pd.DataFrame({"precision_weights": ["fp32", "int8", "int4"],
                              "cf1": [.61, .607, .604], "mb": [1400, 360, 190]})
        self.assertEqual(choose(table), "int8")


class Predictions(TestCase):
    def test_report(self):
        experiments = PREDICTIONS.parents[1]
        cv = pd.read_csv(experiments / "07_weight_quantization/formats.csv")
        journal = pd.read_csv(PREDICTIONS.parent / "test_scores.csv")
        self.assertFalse(journal.duplicated(["series", "version", "seed", "lang", "mode"]).any())
        for mode in [choose(cv), cv.groupby("precision_weights").cf1.mean().idxmax()]:
            table = journal[journal.version == f"{VARIANT}_logit_{mode}"]
            self.check_scores(PREDICTIONS / mode, table)

    @skipUnless((OUTPUT_DIR / "test/scores.csv").exists(), "Needs outputs/ (trained weights): run compact_encoder.final first")
    def test_scores(self):
        for path in OUTPUT_DIR.rglob("scores.csv"):
            self.check_scores(path.parent, pd.read_csv(path))

    def check_scores(self, out, table):
        keys = set(zip(table.lang, table.seed, table["mode"], strict=True))
        self.assertEqual(keys, {(lang, seed, mode) for lang in LANGS for seed in SEEDS
                                for mode in ("raw", "dev", "dev_va")})
        self.assertEqual(len(table), len(keys))
        gold = {lang: load(lang, "test") for lang in LANGS}
        for (lang, seed), group in table.groupby(["lang", "seed"]):
            rows = gold[lang]
            citations = []
            for item in group.itertuples():
                pred = read(prediction_file(out, lang, seed, item.mode))
                self.assertEqual([x.id for x in rows], [x.id for x in pred])
                metrics = score(rows, [x.pairs for x in pred])
                self.assertAlmostEqual(metrics["cf1"], item.official, places=4)
                for key, value in metrics.items():
                    self.assertAlmostEqual(value, getattr(item, key), places=7)
                citations.append([[pair[:2] for pair in x.pairs] for x in pred])
            self.assertEqual(citations[0], citations[1])
            self.assertEqual(citations[0], citations[2])


@skipUnless((OUTPUT_DIR / "test/scores.csv").exists(), "Needs outputs/ (trained weights): run compact_encoder.final first")
class Results(TestCase):
    def test_stopping(self):
        rows = load()
        ids = folds(rows)
        for file in OUTPUT_DIR.glob("*/[0-9]*/*.json"):
            log = json.loads(file.read_text())
            variant, seed = file.parts[-3:-1]
            held = tuple(log["held"])
            check_split(log, rows, ids, held, int(seed))
            self.assertEqual(log["variant"], variant)

            steps = log["history"]
            if len(held) == 2:
                losses = [1-h["val_cf1"] if variant in RECURRENT else h["val_loss"] for h in steps]
                self.assertEqual(np.argmin(losses)+1, log["best_epoch"])
                self.assertEqual(len(losses), log["best_epoch"]+PATIENCE)
            else:
                target = target_loss(variant, held)
                self.assertEqual(target, log["target"])
                self.assertTrue(all(h["train_loss"] > target for h in steps[:-1]))
                self.assertLessEqual(steps[-1]["train_loss"], target)

    def test_outer_labels_not_used(self):
        rows = load()
        ids = folds(rows)
        for i in range(5):
            changed = [replace(x, pairs=[]) if ids[x.id] == i else x for x in rows]
            expected = calibrate(VARIANT, rows, ids, i, logits=True, keep_one=False)
            actual = calibrate(VARIANT, changed, ids, i, logits=True, keep_one=False)
            self.assertEqual(actual, expected)

    def test_replay(self):
        self.check_formats(OUTPUT_DIR, VARIANT)

    @skipUnless((OUTPUT_DIR / "simple/test/scores.csv").exists(), "Needs outputs/simple/: control model layereng")
    def test_simple(self):
        self.check_formats(OUTPUT_DIR / "simple", "layereng")

    @skipUnless((OUTPUT_DIR / "mixed_models/test/scores.csv").exists(), "Needs outputs/mixed_models/: control model mixedeng")
    def test_mixed(self):
        self.check_formats(OUTPUT_DIR / "mixed_models", "mixedeng")

    def check_formats(self, folder, variant):
        cv = pd.read_csv(folder / "formats.csv")
        best = cv.groupby("precision_weights").cf1.mean().idxmax()
        self.assertTrue(cv.model.eq(variant).all())
        self.check_export(folder, variant, choose(cv))
        if best != choose(cv):
            self.check_export(folder / "quality", variant, best)

    def check_export(self, folder, variant, precision):
        out = folder / "test"
        predictor = Extractor(folder / "model")
        config = json.loads((out / "config.json").read_text())
        # For a pair near the 0.30 threshold even the CPU summation order can change the answer.
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(config["threads"])
        self.assertEqual(precision, config["precision"])
        self.assertEqual(predictor.params, config["params"])
        self.assertEqual(predictor.shifts, config["shifts"][str(SEED)])
        self.assertEqual(predictor.shifts_v, config["shifts_v"][str(SEED)])
        self.assertEqual(config["variant"], variant)
        self.assertTrue(predictor.params["logits"])
        self.assertFalse(predictor.params["keep_one"])

        for lang in LANGS:
            rows = load(lang, "test")
            answers = predictor([x.text for x in rows], lang)
            saved = read(out / f"{lang}_{SEED}_dev_va.jsonl")
            self.assertEqual([x.id for x in rows], [x.id for x in saved])
            self.assertEqual(answers, [x.pairs for x in saved])
