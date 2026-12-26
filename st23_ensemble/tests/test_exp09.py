"""Experiment 09: composition of the systems and an end-to-end run with dev in place of dev."""
import importlib.util
import json
from pathlib import Path

import pytest

from dimabsa.data import load_gold, read_jsonl, records_to_dict
from dimabsa.evaluate import fast_cf1

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "09_single_mistral_st2_st3"
spec = importlib.util.spec_from_file_location("exp09_run", EXP / "run.py")
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)
CFG = json.loads((EXP / "config.json").read_text(encoding="utf-8"))
LOAD, EXPECTED = run.e6.Experiment.load, run.Experiment.expected


@pytest.fixture(scope="module")
def exp(official):
    return run.Experiment(CFG)


def test_systems_match_the_plan(exp):
    def votes(n):
        return len(exp.members[n]) * exp.n_answers[n]
    assert {g: ([exp.members[n] for n in names], {(votes(n), votes(n) // 2 + 1) for n in names}) for g, names in exp.groups.items()
            if g not in CFG["exp07_groups"]} == {
        "st2_single": ([["M0"], ["M1"]], {(15, 8)}), "st3_single": ([["M0t"], ["M1t"]], {(15, 8)}),
        "st2_five": ([["M0"], ["M1"]], {(5, 3)}), "st3_five": ([["M0t"], ["M1t"]], {(5, 3)}),
        "st2_four": ([["M0", "M1", "M0t", "M1t"]], {(60, 31)}), "st3_four": ([["M0t", "M1t", "M0", "M1"]], {(60, 31)})}
    old = json.loads((ROOT / CFG["exp06"] / "config.json").read_text(encoding="utf-8"))["groups"]
    for g in CFG["exp07_groups"]:
        assert all(CFG["groups"][g][k] == old[g][k] for k in ("subtask", "vote", "systems"))
    assert {votes(n) for n in exp.exp07_systems} == {120}
    assert all(x["subtask"] == int(g[2]) for g, x in CFG["groups"].items())
    assert {g for g, x in CFG["groups"].items() if x["vote"] == "tuple"} == {"st3_single", "st3_five"}
    assert exp.old_single == {"st2_single_0": (2, "M0"), "st2_single_1": (2, "M1"), "st3_single_0": (3, "M0"), "st3_single_1": (3, "M1")}


def test_five_answers_are_samples_0_to_4_with_threshold_3(exp):
    """Votes are counted directly from the answers file by the field sample."""
    _, _, preds = exp.load("dev")
    assert list(preds) == list(exp.members)
    for system, t, model in (("st2_five_1", 2, "M1"), ("st3_five_0", 3, "M0t")):
        rows = [json.loads(x) for x in exp.files[t][model][0].read("parsed_answers_dev.jsonl").decode().split("\n") if x.strip()]
        for sid, got in preds[system].items():
            n = {}
            for r in rows:
                if r["id"] == sid and r["sample"] <= 4:
                    for key in {tuple(y.lower() for y in x[:-2]) for x in r["tuples"]}:
                        n[key] = n.get(key, 0) + 1
            assert {tuple(y.lower() for y in x[:-2]) for x in got} == {k for k, v in n.items() if v >= 3}


def test_expected_values_come_from_previous_experiments(exp):
    got = {k: round(100 * x, 2) for k, x in EXPECTED(exp).items()}
    assert len(got) == 8 and {k: got[k] for k in got if k[1] == "both" or "single" in k[0]} == {
        ("st2_all", "both"): 63.05, ("st3_all", "both"): 57.38, ("st2_single_0", "without_shift"): 57.22,
        ("st2_single_1", "without_shift"): 55.57, ("st3_single_0", "without_shift"): 53.97, ("st3_single_1", "without_shift"): 53.70}


def test_test_step_needs_decisions(tmp_path):
    with pytest.raises(SystemExit, match="run `run.py dev` first"):
        run.main(["test", "--out", str(tmp_path)])


def test_dev_then_test_end_to_end(official, monkeypatch, tmp_path):
    splits = []

    def load(self, split):
        splits.append(split)
        return LOAD(self, "dev")
    monkeypatch.setattr(run.e6.Experiment, "load", load)
    monkeypatch.setattr(run.Experiment, "expected", lambda self: {})  # the known cF1 refer to the real test
    out, args = tmp_path / "out", ["--out", str(tmp_path / "out")]
    run.main(["dev", *args])
    assert set(splits) == {"dev"} and [f.name for f in out.iterdir()] == ["decisions.json"]
    run.main(["test", *args])
    assert "test" in splits
    d, m = (json.loads((out / f"{k}.json").read_text(encoding="utf-8")) for k in ("decisions", "metrics"))
    assert len(d["systems"]) == 10 and not set(d["systems"]) & set(CFG["exp07_groups"]) and m["inputs"] == d["inputs"]
    groups, systems = m["test"]["groups"], m["test"]["systems"]
    for n, x in d["systems"].items():  # test is replaced by dev
        assert systems[n]["without_shift"]["cF1"] == pytest.approx(x["dev_cF1"]["without_shift"], abs=1e-7)
    for x in groups.values():
        for v in run.VARIANTS:
            assert x[v]["cF1"] == pytest.approx(sum(systems[n][v]["cF1"] for n in x["systems"]) / len(x["systems"]), abs=1e-7)
            assert x[v]["ci_low"] < x[v]["cF1"] < x[v]["ci_high"]
    assert len(m["test"]["comparisons"]) == 6
    for x in m["test"]["comparisons"]:
        for v in run.VARIANTS:
            assert x[v]["diff"] == pytest.approx(groups[x["new"]][v]["cF1"] - groups[x["base"]][v]["cF1"], abs=1e-7)
            assert x[v]["ci_low"] <= x[v]["diff"] <= x[v]["ci_high"]
    assert {f.name for f in (out / "predictions").iterdir()} == {f"test_st{s}_single_{i}_va_shifted.jsonl" for s in (2, 3) for i in (0, 1)}
    for s in (2, 3):
        gold = records_to_dict(load_gold(official["track_a"], s, "rus", "restaurant", "dev"), s)
        saved = records_to_dict(read_jsonl(out / "predictions" / f"test_st{s}_single_0_va_shifted.jsonl"), s)
        assert fast_cf1(saved, gold) == pytest.approx(systems[f"st{s}_single_0"]["both"]["cF1"], abs=1e-7)
    report = (out / "report.md").read_text(encoding="utf-8")
    assert all(f"| — {x} |" in report for x in ("M0", "M1", "M0t", "M1t"))

    monkeypatch.setattr(run.Experiment, "expected", EXPECTED)  # cF1 on dev differs from the known one on test
    with pytest.raises(SystemExit, match="differs from the earlier experiment"):
        run.main(["test", *args])
    d["systems"]["st2_four"]["valence"]["b"] += 0.1
    (out / "decisions.json").write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(SystemExit, match="edited by hand"):
        run.main(["test", *args])
    with pytest.raises(SystemExit, match="not overwriting"):
        run.main(["dev", *args])
