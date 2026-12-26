"""Data preparation, calibration, scoring and the reported numbers. CPU only, no torch."""
import numpy as np
import pytest

from dimabsa.data import (CORPORA, DATA_ROOT, OUTLIER, TRANSLATIONS, Example, audit, digest,
                          exclude_heldout_train, fold_manifest, load, split_train)
from dimabsa.evaluate import official, scores, write_predictions
from dimabsa.final_table import russian_results, translated_results
from dimabsa.shift import fit_linear, fit_shift, linear, shift, sinkhorn
from llm_sft.experiment import compare_backbones, predictions_from


def test_pinned_data_and_folds():
    assert DATA_ROOT.is_dir(), "Clone the official DimABSA2026 repository, see README.md"
    manifest = fold_manifest(DATA_ROOT)
    assert len(manifest) == 1239
    # The folds of the recorded runs.
    assert digest(manifest) == "6082a852181f13c4ba8884404de5b8c5553f20fc4a5911a9060eeb631dbb2e5c"
    assert OUTLIER not in manifest
    prepared = load(DATA_ROOT, TRANSLATIONS, "train")
    assert len([x for x in prepared.inputs if x.corpus == TRANSLATIONS[0]]) == 1960
    assert all(x.id != OUTLIER for x in prepared.inputs)
    mixed = load(DATA_ROOT, CORPORA, "train")
    for fold in range(5):
        sets = split_train(prepared, 42, manifest, fold)
        groups = [{x.group for x in s.inputs} for s in sets]
        assert not any(a & b for i, a in enumerate(groups) for b in groups[i + 1:])
        assert all(manifest[x.id] == fold for x in sets[2].inputs)
        mixed_inner = split_train(mixed, 42, manifest, fold)[1]
        assert {x.key for x in mixed_inner.inputs if x.corpus in TRANSLATIONS} == {
            x.key for x in sets[1].inputs}
    assert audit(DATA_ROOT)["overlap"]["train/test"]["ids"] == 0


def test_gold_and_perturbed_dev(tmp_path):
    dev = load(DATA_ROOT, TRANSLATIONS[:1], "dev")
    test_inputs = load(DATA_ROOT, TRANSLATIONS[:1], "test", labels=False)
    assert "VA" not in vars(test_inputs[0])
    assert len(dev.inputs) == 81
    assert len(load(DATA_ROOT, TRANSLATIONS[:1], "dev2").inputs) == 84
    path = tmp_path / "pred.jsonl"
    gold = DATA_ROOT / "task-dataset/track_a/subtask_1/rus/rus_restaurant_dev_task1.jsonl"
    for bias in [0., .2345]:
        values = shift(dev.labels, bias)
        write_predictions(path, dev.inputs, values)
        got = official(DATA_ROOT, path, gold, tmp_path / "evaluator.log")
        assert got["RMSE_VA"] == pytest.approx(scores(values.round(2), dev.labels)["RMSE_VA"])
    assert got["RMSE_VA"] > 0
    with pytest.raises(ValueError):
        write_predictions(path, [dev.inputs[0]] * 2, dev.labels[:2])


def test_calibrations_and_key_alignment(tmp_path):
    gold = np.array([[2., 2.], [3., 4.], [4., 5.], [5., 6.]])
    predictions = gold + [0, .7]
    summary = fit_shift(predictions, gold, ["r1", "r1", "r2", "r3"])
    assert summary["apply"] and summary["bias"] == pytest.approx(.7)
    assert shift(predictions, summary["bias"]) == pytest.approx(gold)
    both = gold + [.4, .7]
    valence = fit_shift(both, gold, ["r1", "r1", "r2", "r3"], axis=0)
    assert valence["apply"] and valence["bias"] == pytest.approx(.4)
    assert shift(both, .7, valence["bias"]) == pytest.approx(gold)
    assert shift(both, 0., 9.)[:, 0] == pytest.approx(np.ones(4))
    assert linear(predictions, fit_linear(predictions, gold)) == pytest.approx(gold)
    assert sinkhorn(predictions, gold).mean(0) == pytest.approx(gold.mean(0), abs=1e-7)
    path = tmp_path / "pred.jsonl"
    a, b = [Example(TRANSLATIONS[0], k, "aspect", "text") for k in ("a", "b")]
    write_predictions(path, [b, a], [[2., 4.], [3., 5.]])
    saved = path.with_suffix(".full.json")
    assert predictions_from(saved, [a, b]) == pytest.approx(np.array([[3., 5.], [2., 4.]]))
    with pytest.raises(ValueError):
        predictions_from(saved, [a])
    assert scores(np.ones((4, 2)), gold)["PCC_A"] is None


def test_training_pairs_after_removing_heldout_reviews():
    data = load(DATA_ROOT, CORPORA, "train")
    assert len(data.inputs) == 34100
    assert len(exclude_heldout_train(DATA_ROOT, data).inputs) == 27947


def test_backbone_selection_rule():
    rows = [{"candidate": model, "fold": fold, "seed": seed,
             "score": (1.2 if fold == 0 else .8) if model == "new" else 1.}
            for fold in range(5) for seed in [42, 43] for model in ["base", "new"]]
    assert compare_backbones(rows, ["base", "new"])[0] == "new"
    for row in rows:
        if row["candidate"] == "new" and row["fold"] == 1:
            row["score"] = 1.1
    assert compare_backbones(rows, ["base", "new"])[0] == "base"


def test_reported_results_are_reproduced_from_stored_predictions():
    russian, _ = russian_results()  # also checks every row against the recorded metrics
    rmse = russian.set_index(["system", "variant"])["RMSE_VA"].round(5)
    assert rmse["ensemble_a", "arousal_valence"] == 1.17896
    assert rmse["ensemble_b", "arousal_valence"] == 1.18578
    assert rmse["ensemble_a", "arousal"] == 1.19539
    assert rmse["ensemble_b", "arousal"] == 1.20261
    translated = translated_results().set_index(["corpus", "system"])["RMSE_VA"].round(3)
    assert translated["ukr_restaurant", "ensemble_a"] == 1.381
    assert translated["tat_restaurant", "ensemble_b"] == 1.664
