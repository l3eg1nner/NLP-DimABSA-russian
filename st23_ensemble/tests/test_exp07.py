"""Experiment 07: shift of valence and arousal on hand-made tuples and an end-to-end run with dev in place of dev."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

import test_exp06 as t6
from dimabsa.bootstrap import review_weights
from dimabsa.data import read_jsonl, records_to_dict
from dimabsa.evaluate import fast_cf1
from dimabsa.shift import (AROUSAL, VALENCE, apply_arousal_shift, apply_va_shift, bootstrap_arousal_shift, bootstrap_shift,
                           estimate_arousal_shift, estimate_shift)

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "07_valence_and_arousal_shift_st2_st3"
spec = importlib.util.spec_from_file_location("exp07_run", EXP / "run.py")
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)
CFG = json.loads((EXP / "config.json").read_text(encoding="utf-8"))
sandbox = t6.sandbox  # fixture: real runs with dev in place of dev


def t(v, a, aspect="еда"):
    return (aspect, "вкусная", v, a)


def decision(b_v=0.4, b_a=1.0, use_v=True, use_a=True):
    return {"valence": {"b": b_v, "apply": use_v}, "arousal": {"b": b_a, "apply": use_a}}


# ---------- Shift ----------
def test_both_constants_are_subtracted_and_clipped():
    pred = {"r:1": [t(8.0, 7.0), t(1.2, 1.5, "сервис"), t(9.0, 9.0, "чай")]}
    assert apply_va_shift(pred, 0.5, 1.0)["r:1"] == [t(7.5, 6.0), t(1.0, 1.0, "сервис"), t(8.5, 8.0, "чай")]
    assert apply_va_shift(pred, -0.5, -1.0)["r:1"] == [t(8.5, 8.0), t(1.7, 2.5, "сервис"), t(9.0, 9.0, "чай")]
    assert pred["r:1"][0] == t(8.0, 7.0)
    assert apply_va_shift(pred, 0.0, 1.0) == apply_arousal_shift(pred, 1.0)
    with pytest.raises(ValueError, match="finite"):
        apply_va_shift(pred, float("nan"), 1.0)


def test_each_constant_is_estimated_on_its_own_field_and_the_same_samples():
    gold = {f"r{i}:1": [t(5.0, 5.0)] for i in range(4)}
    pred = {f"r{i}:1": [t(5.0 + i, 6.0 + 2 * i)] for i in range(4)}
    v, a = (estimate_shift(pred, gold, 2, f) for f in (VALENCE, AROUSAL))
    assert (v["b"], a["b"], v["n_pairs"]) == (1.5, 4.0, 4) and a == estimate_arousal_shift(pred, gold, 2)
    b_v, b_a = (bootstrap_shift(pred, gold, 2, f, n_boot=50) for f in (VALENCE, AROUSAL))
    assert np.allclose(b_a, 1 + 2 * b_v) and (b_a == bootstrap_arousal_shift(pred, gold, 2, n_boot=50)).all()


@pytest.mark.parametrize("use_v, use_a, arousal, both", [
    (True, True, (7.0, 6.0), (6.6, 6.0)), (False, True, (7.0, 6.0), (7.0, 6.0)),
    (True, False, (7.0, 7.0), (6.6, 7.0)), (False, False, (7.0, 7.0), (7.0, 7.0))])
def test_variant_uses_only_constants_that_passed(use_v, use_a, arousal, both):
    pred, d = {"r:1": [t(7.0, 7.0)]}, decision(use_v=use_v, use_a=use_a)
    got = {v: run.shifted(pred, d, v)["r:1"][0][-2:] for v in run.VARIANTS}
    assert got == {"without_shift": (7.0, 7.0), "arousal": arousal, "both": pytest.approx(both)}


@pytest.mark.parametrize("noise_v, noise_a, passed", [(0.1, 3.0, (True, False)), (3.0, 0.1, (False, True)), (0.1, 0.1, (True, True))])
def test_three_se_rule_is_checked_for_each_constant(noise_v, noise_a, passed):
    """The error of each field is 0.5 ± noise: with a large spread over reviews the constant does not pass the rule."""
    gold = {f"r{i}:1": [t(5.0, 5.0)] for i in range(10)}
    pred = {f"r{i}:1": [t(5.5 + (-1) ** i * noise_v, 5.5 + (-1) ** i * noise_a)] for i in range(10)}
    exp = object.__new__(run.Experiment)
    exp.cfg = {"n_boot": 1000, "bootstrap_seed_dev": 1, "shift_min_se_ratio": 3}
    exp.subtask, exp.groups = {"x": 2}, {"x": ["x"]}
    a = estimate_arousal_shift(pred, gold, 2, n_boot=1000, seed=1)
    exp.old_decisions = {"x": run.e5.rounded({**a, "apply": passed[1]})}
    d = exp.decide({"x": pred}, {2: gold})
    x = d["systems"]["x"]
    assert tuple(x[k]["apply"] for k in run.FIELDS) == passed
    # A rejected constant is not applied on dev either dev.
    cf1 = x["dev_cF1"]
    assert (cf1["both"] == cf1["arousal"]) is (not passed[0]) and (cf1["arousal"] == cf1["without_shift"]) is (not passed[1])
    assert d["groups"]["x"]["both_minus_arousal"]["diff"] == pytest.approx(cf1["both"] - cf1["arousal"], abs=1e-7)
    exp.old_decisions["x"]["b"] += 0.1
    with pytest.raises(SystemExit, match="the arousal shift differs"):
        exp.decide({"x": pred}, {2: gold})


def test_leave_one_review_out_does_not_use_own_review():
    gold = {"r1:1": [t(5.0, 5.0)], "r1:2": [t(5.0, 5.0)], "r2:1": [t(5.0, 5.0)]}
    pred = {"r1:1": [t(6.0, 7.0)], "r1:2": [t(8.0, 7.0)], "r2:1": [t(5.5, 5.25)]}
    got = run.loo_shifted(pred, gold, 2, ["valence", "arousal"])  # r1: b = 0.5 and 0.25 from r2; r2: b = 2 and 2 from r1
    assert got == {"r1:1": [t(5.5, 6.75)], "r1:2": [t(7.5, 6.75)], "r2:1": [t(3.5, 3.25)]}
    assert run.loo_shifted(pred, gold, 2, ["arousal"])["r1:1"] == [t(6.0, 6.75)]
    assert run.loo_shifted(pred, gold, 2, []) == pred


def test_bootstrap_with_both_constants():
    rng = np.random.default_rng(0)
    gold = {f"r{i}:1": [t(*rng.uniform(2, 8, 2).round(2))] for i in range(20)}
    pred = {s: [t(*rng.uniform(1, 9, 2)), t(5.0, 5.0, "лишнее")] for s in gold}
    w, b = review_weights(20, 30, 1), rng.normal(0.5, 1, (30, 2))
    got = run.boot_cf1_shifted(pred, gold, w, b)
    for i in (0, 7, 29):  # each resample has its own pair of constants
        q = apply_va_shift(pred, *b[i])
        assert got[i] == pytest.approx(run.e5.boot_cf1(run.review_counts(q, gold), w[i:i + 1])[0], abs=1e-9)
    only_a = b * [False, True]
    assert np.array_equal(run.boot_cf1_shifted(pred, gold, w, only_a), run.e5.boot_cf1_shifted(pred, gold, w, b[:, 1]))


def test_polarity_diagnostic():
    gold = {"r:1": [t(7.0, 6.0), t(2.0, 6.0, "сервис"), t(8.0, 8.0, "чай")]}
    got = run.polarity({"r:1": [t(8.0, 6.0), t(2.0, 5.0, "сервис"), t(1.0, 1.0, "мимо")]}, gold)
    q = 1 - 1 / 128 ** 0.5
    assert got == {"positive": {"n_pairs": 1, "valence_error": 1.0, "arousal_error": 0.0, "va_quality": pytest.approx(q)},
                   "negative": {"n_pairs": 1, "valence_error": 0.0, "arousal_error": -1.0, "va_quality": pytest.approx(q)}}


# ---------- End-to-end run ----------
@pytest.fixture
def make(sandbox, monkeypatch, tmp_path):
    """Experiment 06 on replaced data (only the systems used in 07) and a config.json on top of it."""
    monkeypatch.setattr(run.e6, "load_gold", lambda *a: t6.REAL_LOAD(*a[:-1], "dev"))

    def build(name="e", garbage=False):
        args06, folder = sandbox(f"{name}06", garbage=garbage)
        path = Path(args06[1])
        cfg = json.loads(path.read_text(encoding="utf-8"))
        cfg |= {"groups": {g: cfg["groups"][g] for g in CFG["groups"]}, "comparisons": []}
        path.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
        t6.run.main(["dev", *args06])
        if not garbage:
            t6.run.main(["test", *args06])
        else:
            inputs = json.loads((folder / "decisions.json").read_text())["inputs"]
            (folder / "metrics.json").write_text(json.dumps({"inputs": inputs, "test": {"systems": {}}}))
        (folder / "config.json").write_bytes(path.read_bytes())
        config, out = tmp_path / f"{name}.json", tmp_path / f"{name}07"
        config.write_text(json.dumps({**CFG, "exp06": str(folder)}))
        return ["--config", str(config), "--out", str(out)], out, folder
    return build


def test_dev_then_test_end_to_end(make, official):
    args, out, folder = make()
    run.main(["dev", *args])
    assert [f.name for f in out.iterdir()] == ["decisions.json"]
    run.main(["test", *args])
    first = {f.relative_to(out).as_posix(): f.read_bytes() for f in out.rglob("*") if f.is_file()}
    assert set(first) == {"decisions.json", "metrics.json", "upper_bound.json", "report.md", "predictions/test_st2_all_va_shifted.jsonl",
                          "predictions/test_st3_all_va_shifted.jsonl"}
    d, m = json.loads(first["decisions.json"]), json.loads(first["metrics.json"])
    old = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))["test"]["groups"]
    assert len(d["systems"]) == 6 and m["inputs"] == d["inputs"]
    for g, x in m["test"]["groups"].items():  # the previous variants repeat 06 together with the intervals
        for v, state in (("without_shift", "without_shift"), ("arousal", "final")):
            assert x["variants"][v] == pytest.approx(old[g][state], abs=1e-7)
            diff = x[f"both_minus_{v}"]
            assert diff["diff"] == pytest.approx(x["variants"]["both"]["cF1"] - x["variants"][v]["cF1"], abs=1e-7)
            assert diff["ci_low"] < diff["diff"] < diff["ci_high"]
    for s in (2, 3):
        gold = records_to_dict(t6.REAL_LOAD(official["track_a"], s, "rus", "restaurant", "dev"), s)
        saved = records_to_dict(read_jsonl(out / "predictions" / f"test_st{s}_all_va_shifted.jsonl"), s)
        assert fast_cf1(saved, gold) == pytest.approx(m["test"]["groups"][f"st{s}_all"]["variants"]["both"]["cF1"], abs=1e-7)
    for x in m["diagnostics_not_for_selection"]["polarity"].values():
        assert all(x["both"][k]["arousal_error"] == x["arousal"][k]["arousal_error"] for k in ("positive", "negative"))
    bound = json.loads(first["upper_bound.json"])
    assert set(bound) == {"test_st3_all_va_shifted"}
    x = bound["test_st3_all_va_shifted"]
    assert x["cF1"] == m["test"]["groups"]["st3_all"]["variants"]["both"]["cF1"] <= x["cF1_perfect_category"] <= 1
    assert "| Arousal only |" in first["report.md"].decode()

    run.main(["dev", *args])
    run.main(["test", *args])
    assert {f.relative_to(out).as_posix(): f.read_bytes() for f in out.rglob("*") if f.is_file()} == first

    path = out / "decisions.json"  # edited decisions
    d["systems"]["st2_all"]["valence"]["b"] += 0.1
    path.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(SystemExit, match="edited by hand"):
        run.main(["test", *args])
    with pytest.raises(SystemExit, match="not overwriting"):
        run.main(["dev", *args])
    path.write_bytes(first["decisions.json"])

    config = Path(args[1])  # changed inputs: own config.json, files of experiment 06, answers of the models
    before = config.read_text()
    config.write_text(json.dumps({**json.loads(before), "main_groups": ["st2_all"]}))
    with pytest.raises(SystemExit, match="config_sha256"):
        run.main(["test", *args])
    config.write_text(before)
    for name in ("config", "decisions"):
        f = folder / f"{name}.json"
        before = f.read_bytes()
        f.write_bytes(before + b"\n")
        with pytest.raises(SystemExit, match=f"exp06/{name}_sha256"):
            run.main(["test", *args])
        f.write_bytes(before)
    run.main(["test", *args])
    runs = Path(json.loads((folder / "config.json").read_text())["sources"]["2"]["runs_dir"])
    answers = min(runs.glob("*/parsed_answers_test.jsonl"))
    answers.write_bytes(b"x\n" * answers.read_bytes().count(b"\n"))  # the number of answers depends on the model
    with pytest.raises(SystemExit, match="the runs"):
        run.main(["test", *args])


@pytest.mark.parametrize("state, variant", [("without_shift", "without_shift"), ("final", "arousal")])
def test_numbers_of_experiment_06_must_be_reproduced(make, state, variant):
    args, out, folder = make()
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    metrics["test"]["systems"]["st3_all"][state]["cF1"] += 1e-4
    (folder / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    run.main(["dev", *args])
    with pytest.raises(SystemExit, match=f"st3_all, {variant}: cF1 .* differs from experiment 06"):
        run.main(["test", *args])
    assert [f.name for f in out.iterdir()] == ["decisions.json"]


def test_dev_step_does_not_parse_test(make, monkeypatch):
    """Garbage instead of test answers, test gold cannot be opened: the decisions stay the same."""
    good, bad = make("good"), make("bad", garbage=True)
    monkeypatch.setattr(run.e6, "load_gold", lambda *a: pytest.fail("the dev step opened test") if a[-1] == "test" else t6.REAL_LOAD(*a))
    (x, y) = ({}, {})
    for (args, out, _), result in ((good, x), (bad, y)):
        run.main(["dev", *args])
        result |= json.loads((out / "decisions.json").read_text())
    assert x["systems"] == y["systems"] and x["groups"] == y["groups"] and x["inputs"] != y["inputs"]


def test_test_step_needs_decisions(tmp_path):
    with pytest.raises(SystemExit, match="run `run.py dev` first"):
        run.main(["test", "--out", str(tmp_path)])


def test_dev_arousal_variant_matches_experiment_06(official, tmp_path):
    """Real data, dev only: without the shift and with arousal only the numbers equal those in decisions.json of experiment 06."""
    run.main(["dev", "--out", str(tmp_path)])
    got = json.loads((tmp_path / "decisions.json").read_text(encoding="utf-8"))["systems"]
    old = json.loads((ROOT / CFG["exp06"] / "decisions.json").read_text(encoding="utf-8"))["systems"]
    for n, x in got.items():
        assert x["arousal"] == {k: old[n][k] for k in x["arousal"]}
        assert x["dev_cF1"]["without_shift"] == pytest.approx(old[n]["dev_cF1_without_shift"], abs=1e-7)
        assert x["dev_cF1"]["arousal"] == pytest.approx(old[n]["dev_cF1_shift_leave_one_review_out"], abs=1e-7)
