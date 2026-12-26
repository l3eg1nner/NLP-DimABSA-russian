"""Experiment 06: combining ST2 and ST3 votes on hand-made tuples and an end-to-end run with dev in place of dev."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from dimabsa.data import load_gold, read_jsonl, records_to_dict
from dimabsa.evaluate import fast_cf1
from dimabsa.shift import apply_arousal_shift, estimate_arousal_shift

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "06_mistral_gemma_joint_ensemble_st2_st3"
spec = importlib.util.spec_from_file_location("exp06_run", EXP / "run.py")
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)
CFG = json.loads((EXP / "config.json").read_text(encoding="utf-8"))
ALL = CFG["groups"]["st2_all"]["systems"][0]
FOOD, MENU = "FOOD#QUALITY", "FOOD#STYLE_OPTIONS"


def p2(v=7.0, ar=6.0, a="еда", o="вкусная"):
    return (a, o, v, ar)


def p3(c=FOOD, v=7.0, ar=6.0, a="еда", o="вкусная"):
    return (a, c, o, v, ar)


def build(subtask, models, votes, vote=None):
    """If the voting rule is not given, it is taken from config.json by the members of the group."""
    vote = vote or next(x["vote"] for x in CFG["groups"].values() if x["subtask"] == subtask and models in x["systems"])
    return run.build_system(subtask, models, votes, vote)


def pool(**votes):
    """Answers of the eight models to sentence r:1. M0=[...] gives the first answers, the rest up to 15 are empty."""
    return {t: {m: [{"r:1": list(x)} for x in (votes.get(m, []) + [[]] * 15)[:15]] for m in CFG["sources"][str(t)]["models"].values()}
            for t in (2, 3)}


# ---------- Configuration ----------
def test_config_matches_the_plan():
    g = {k: x["systems"] for k, x in CFG["groups"].items()}
    st2, st3 = ["M0", "M1", "G0", "G1"], ["M0t", "M1t", "G0t", "G1t"]
    assert g["st2_four"] == [st2] and g["st3_four"] == g["st3_four_pairs"] == [st3] and g["st2_all"] == g["st3_all"] == [st2 + st3]
    assert g["st2_control"] == [["M0", "G0", "M0t", "G0t"], ["M1", "G1", "M1t", "G1t"]]
    assert g["st2_exp04"] == [["M0", "G0"], ["M1", "G1"]] and g["st3_exp05"] == [["M0t", "G0t"], ["M1t", "G1t"]]
    assert all(x["subtask"] == int(k[2]) for k, x in CFG["groups"].items())
    assert {k for k, x in CFG["groups"].items() if x["vote"] == "tuple"} == {"st3_exp05", "st3_four"}
    assert {x["vote"] for x in CFG["groups"].values()} == {"pair", "tuple"}
    assert {(x["new"], x["base"]) for x in CFG["comparisons"]} == {
        ("st2_all", "st2_exp04"), ("st3_all", "st3_exp05"), ("st2_four", "st2_exp04"), ("st3_four", "st3_exp05"),
        ("st2_all", "st2_four"), ("st3_all", "st3_four"), ("st2_control", "st2_four"),
        ("st3_all", "st3_four_pairs"), ("st3_four_pairs", "st3_four")}
    for name in ("04_mistral_gemma_ensemble_st2", "05_mistral_gemma_ensemble_st3"):
        old = json.loads((ROOT / "experiments" / name / "config.json").read_text(encoding="utf-8"))
        assert all(CFG[k] == old[k] for k in ("n_sentences", "shift_min_se_ratio", "n_boot", "bootstrap_seed_dev", "bootstrap_seed_test"))


# ---------- Combining votes ----------
def test_st3_answer_becomes_one_vote_per_pair():
    got = run.st3_as_pairs({"r:1": [p3(FOOD, 6.0, 4.0), p3(a="сервис"), p3(MENU, 8.0, 7.0, a="Еда")], "r:2": []})
    assert got == {"r:1": [p2(7.0, 5.5), p2(a="сервис")], "r:2": []}


def test_repeated_pair_inside_st3_answer_does_not_vote_twice():
    # 15 + 15 ST2 votes and 30 of 45 ST3 answers where the pair is written twice: 60 votes, not 90.
    twice = [[p3(FOOD), p3(MENU)]] * 15
    votes = pool(M0=[[p2()]] * 15, M1=[[p2()]] * 15, M0t=twice, M1t=twice)
    assert build(2, ALL, votes)["r:1"] == []
    votes[2]["G0"][14] = {"r:1": [p2()]}
    assert build(2, ALL, votes)["r:1"] == [p2()]


@pytest.mark.parametrize("subtask, models, yes, kept", [
    (2, ALL[:4], 31, True), (2, ALL[:4], 30, False), (3, ALL[4:], 31, True), (3, ALL[4:], 30, False),
    (2, ALL, 61, True), (2, ALL, 60, False), (3, ALL, 61, True), (3, ALL, 60, False),
    (2, ["M0", "G0", "M0t", "G0t"], 31, True), (2, ["M0", "G0", "M0t", "G0t"], 30, False),
    (2, ["M0", "G0"], 16, True), (2, ["M0", "G0"], 15, False), (3, ["M0t", "G0t"], 16, True), (3, ["M0t", "G0t"], 15, False)])
def test_strict_majority_with_empty_answers_in_denominator(subtask, models, yes, kept):
    votes = {m: [[p3() if m.endswith("t") else p2()]] * max(0, min(15, yes - 15 * i)) for i, m in enumerate(models)}
    want = [p2() if subtask == 2 else p3()] if kept else []
    assert build(subtask, models, pool(**votes))["r:1"] == want


def test_case_is_ignored_and_va_averaged_over_all_votes():
    votes = pool(M0=[[p2(6.0, 5.0, "Еда")]] * 15, G0=[[p2(6.0, 5.0)]] * 15, M0t=[[p3(FOOD, 7.0, 6.0, o="ВКУСНАЯ")]] * 15,
                 G0t=[[p3("food#quality", 9.0, 8.0), p3(MENU, 7.0, 6.0)]] * 15, G1t=[[p3(FOOD, 1.0, 1.0)]])
    want = (15 * 6 + 15 * 6 + 15 * 7 + 15 * 8 + 1) / 61, (15 * 5 + 15 * 5 + 15 * 6 + 15 * 7 + 1) / 61
    (a, o, *va), = build(2, ALL, votes)["r:1"]
    assert (a, o) == ("Еда", "вкусная") and va == pytest.approx(want)  # spelling of the first vote
    (a, c, o, *va), = build(3, ALL, votes)["r:1"]
    assert (a, c, o) == ("Еда", FOOD, "вкусная") and va == pytest.approx(want)


# ---------- Category ----------
def test_category_is_the_majority_of_st3_answers():
    st3 = [{"r:1": x} for x in ([p3(FOOD)], [p3(MENU), p3(MENU)], [p3(FOOD), p3(MENU)], [p3(MENU)], [p3("X#Y", a="другое")] * 9, [])]
    assert run.add_category({"r:1": [p2()]}, st3) == {"r:1": [p3(MENU)]}  # 3 answers against 2; a repeat within an answer is not counted


@pytest.mark.parametrize("order", [(MENU, FOOD), (FOOD, MENU)])
def test_category_tie_goes_to_the_first_by_alphabet(order):
    assert run.add_category({"r:1": [p2()]}, [{"r:1": [p3(c)]} for c in order]) == {"r:1": [p3(FOOD)]}


def test_category_case_is_ignored_and_first_spelling_wins():
    st3 = [{"r:1": [p3(c)]} for c in (MENU, "food#quality", FOOD)]
    assert run.add_category({"r:1": [p2()]}, st3) == {"r:1": [p3("food#quality")]}


def test_category_needs_at_least_one_st3_vote():
    with pytest.raises(ValueError, match="ST3 votes"):
        run.add_category({"r:1": [p2()]}, [{"r:1": []}])


def test_split_category_survives_only_with_all_eight():
    votes = pool(M0=[[p2()]] * 15, M1=[[p2()]] * 15, G0=[[p2()]] * 15, M0t=[[p3(FOOD)]] * 15, M1t=[[p3(FOOD)]] * 15,
                 G0t=[[p3(MENU)]] * 15, G1t=[[p3(MENU)]] * 14)
    assert build(3, ALL[4:], votes)["r:1"] == []  # 30 and 29 votes out of 60
    assert build(3, ALL, votes)["r:1"] == [p3(FOOD)]


@pytest.mark.parametrize("yes, kept", [(31, True), (30, False)])
def test_four_st3_models_voting_for_pairs(yes, kept):
    # The triple cannot win: 16 against 15 (14) out of 60; the pair gets 31 (30), the category is that of the majority.
    votes = pool(M0t=[[p3(FOOD, 5.0)]] * 15, M1t=[[p3(MENU, 9.0)]] * 15, G0t=[[p3(MENU, 9.0)]] * (yes - 30))
    assert build(3, ALL[4:], votes, "tuple")["r:1"] == []
    got = build(3, ALL[4:], votes, "pair")["r:1"]
    assert got == ([p3(MENU, pytest.approx((15 * 5 + 16 * 9) / 31))] if kept else [])


def test_vote_rule_is_checked():
    with pytest.raises(ValueError, match="Only ST3 models"):
        build(3, ALL, pool(), "tuple")
    with pytest.raises(ValueError, match="pair or tuple"):
        build(2, ALL, pool(), "majority")


def test_pair_quality_ignores_category_va_and_repeats():
    gold = {"a": [p3(FOOD), p3(MENU), p3(a="сервис")], "b": [p3()]}
    pred = {"a": [p3("X#Y", 1.0, a="Еда"), p3(a="мимо")], "b": []}
    assert run.pair_quality(pred, gold) == {"matched": 1, "predicted": 2, "gold": 3, "P": 0.5, "R": 1 / 3, "F1": 0.4}


# ---------- End-to-end run ----------
REAL_LOAD = load_gold


@pytest.fixture
def sandbox(official, tmp_path, monkeypatch):
    """Real runs with dev answers in place of test answers; test gold is replaced by dev.

    The "published" numbers of 04 and 05 are computed here independently of run.py of 06. Returns a function that writes config.json.
    """
    monkeypatch.setattr(run, "load_gold", lambda *a: REAL_LOAD(*a[:-1], "dev"))
    e5, n_sentences = run.e5, {"dev": 48, "test": 48}

    def make(name, garbage=False, error=0.0):
        base, cfg = tmp_path / f"data_{name}", {**CFG, "n_sentences": n_sentences, "n_boot": 500, "sources": {}}
        for t, src in CFG["sources"].items():
            runs = base / f"runs{t}"
            for folder in (ROOT / src["runs_dir"]).iterdir():
                files = e5.RunFiles(folder)
                (runs / folder.name).mkdir(parents=True)
                dev = files.read("parsed_answers_dev.jsonl")
                bad = f"not JSON {folder.name}\n".encode() * dev.count(b"\n")
                for n, data in (("config.json", files.read("config.json")), ("train_meta.json", files.read("train_meta.json")),
                                ("parsed_answers_dev.jsonl", dev), ("parsed_answers_test.jsonl", bad if garbage else dev)):
                    (runs / folder.name / n).write_bytes(data)
            old = json.loads((ROOT / src["config"]).read_text(encoding="utf-8"))
            found, info = e5.find_runs(runs, {**old, "n_sentences": n_sentences})
            records = REAL_LOAD(official["track_a"], int(t), "rus", "restaurant", "dev")
            gold = records_to_dict(records, int(t))
            answers = {m: e5.load_answers(f, "dev", info[m]["n_samples"], records, int(t)) for m, f in found.items()}
            raw = [e5.build_system(old["systems"][s], answers) for s in old["main_pairs"]]
            bs = [estimate_arousal_shift(p, gold, int(t), n_boot=500) for p in raw]
            assert all(abs(x["b"]) > 3 * x["se"] for x in bs)
            main = {"without_shift": np.mean([fast_cf1(p, gold) for p in raw]) + error,
                    "final": np.mean([fast_cf1(apply_arousal_shift(p, x["b"]), gold) for p, x in zip(raw, bs)]) + error}
            metrics = base / f"metrics{t}.json"
            metrics.write_text(json.dumps({"inputs": {"runs": info}, "test": {"main": {s: {"cF1": x} for s, x in main.items()}}}))
            cfg["sources"][t] = {**src, "runs_dir": str(runs), "metrics": str(metrics)}
        path = base / "config.json"
        path.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
        return ["--config", str(path), "--out", str(tmp_path / name)], tmp_path / name
    return make


def test_dev_then_test_end_to_end(sandbox, official):
    args, out = sandbox("ok")
    run.main(["dev", *args])
    assert [f.name for f in out.iterdir()] == ["decisions.json"]
    run.main(["test", *args])
    first = {f.relative_to(out).as_posix(): f.read_bytes() for f in out.rglob("*") if f.is_file()}
    d, m = json.loads(first["decisions.json"])["systems"], json.loads(first["metrics.json"])
    assert len(d) == 11 and m["decisions"] == d
    for n, x in m["test"]["systems"].items():  # test is replaced by dev, so cF1 without the shift equals that of the step dev
        assert x["without_shift"]["cF1"] == pytest.approx(d[n]["dev_cF1_without_shift"], abs=1e-7)
    control = m["test"]["groups"]["st2_control"]
    assert control["systems"] == ["st2_control_0", "st2_control_1"]
    assert control["final"]["cF1"] == pytest.approx(np.mean([m["test"]["systems"][n]["final"]["cF1"] for n in control["systems"]]))
    for t in (2, 3):  # intervals and predictions
        gold = records_to_dict(REAL_LOAD(official["track_a"], t, "rus", "restaurant", "dev"), t)
        name = f"st{t}_all"
        for state, suffix in (("without_shift", ""), ("final", "_shifted")):
            x = m["test"]["groups"][name][state]
            assert x["ci_low"] < x["cF1"] < x["ci_high"]
            saved = records_to_dict(read_jsonl(out / "predictions" / f"test_{name}{suffix}.jsonl"), t)
            assert fast_cf1(saved, gold) == pytest.approx(x["cF1"], abs=1e-7)
    pairs = m["diagnostics_not_for_selection"]["pairs"]
    assert {k: pairs["st2_all"][k] for k in ("predicted",)} == {k: pairs["st3_all"][k] for k in ("predicted",)}  # the same pairs
    assert len(m["test"]["comparisons"]) == 9 and set(m["diagnostics_not_for_selection"]["category"]) == {
        "st3_exp05_0", "st3_exp05_1", "st3_four", "st3_four_pairs", "st3_all"}
    for x in m["test"]["comparisons"]:
        for s in run.STATES:
            g = m["test"]["groups"]
            assert x[s]["diff"] == pytest.approx(g[x["new"]][s]["cF1"] - g[x["base"]][s]["cF1"], abs=1e-7)
            assert x[s]["ci_low"] <= x[s]["diff"] <= x[s]["ci_high"]
    report = first["report.md"].decode()
    assert "**ST2, main: all eight**" in report and "PALI" in report and report.count("exp0") == 0

    run.main(["dev", *args])
    run.main(["test", *args])
    assert {f.relative_to(out).as_posix(): f.read_bytes() for f in out.rglob("*") if f.is_file()} == first

    path, d = out / "decisions.json", json.loads(first["decisions.json"])
    d["systems"]["st2_all"]["b"] += 0.1
    path.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(SystemExit, match="edited by hand"):
        run.main(["test", *args])
    with pytest.raises(SystemExit, match="not overwriting"):
        run.main(["dev", *args])
    path.write_bytes(first["decisions.json"])
    cfg = Path(args[1])
    cfg.write_text(json.dumps({**json.loads(cfg.read_text()), "n_boot": 499}))
    with pytest.raises(SystemExit, match="config_sha256"):
        run.main(["test", *args])


def test_dev_step_does_not_parse_test(sandbox, monkeypatch):
    """Garbage instead of test answers, test gold cannot be opened: the decisions stay the same, and the test step notices changed inputs."""
    monkeypatch.setattr(run, "load_gold", lambda *a: pytest.fail("the dev step opened test") if a[-1] == "test" else REAL_LOAD(*a))
    (good, a), (bad, b) = sandbox("good"), sandbox("garbage", garbage=True)
    run.main(["dev", *good])
    run.main(["dev", *bad])
    x, y = (json.loads((f / "decisions.json").read_text()) for f in (a, b))
    assert x["systems"] == y["systems"] and x["inputs"] != y["inputs"]
    (b / "decisions.json").write_bytes((a / "decisions.json").read_bytes())
    with pytest.raises(SystemExit, match="parsed_answers_test"):
        run.main(["test", *bad])


def test_runs_must_be_those_of_the_previous_experiments(sandbox):
    args, _ = sandbox("runs")
    folder = next((Path(args[1]).parent / "runs2").glob("gemma*seed1"))
    (folder / "parsed_answers_test.jsonl").write_bytes(b"x\n" * 720)
    with pytest.raises(SystemExit, match="ST2: the runs differ"):
        run.main(["dev", *args])


def test_previous_main_systems_must_be_reproduced(sandbox):
    args, out = sandbox("wrong", error=0.001)
    run.main(["dev", *args])
    with pytest.raises(SystemExit, match="st2_exp04, without_shift: the recomputed cF1"):
        run.main(["test", *args])
    assert [f.name for f in out.iterdir()] == ["decisions.json"]


def test_test_step_needs_decisions(tmp_path):
    with pytest.raises(SystemExit, match="run `run.py dev` first"):
        run.main(["test", "--out", str(tmp_path)])


def test_dev_numbers_of_previous_systems_match_experiments_04_and_05(official, tmp_path):
    """Real data, dev only: the shift constants and cF1 of the systems of 04 and 05 equal those in their decisions.json."""
    run.main(["dev", "--out", str(tmp_path)])
    got = json.loads((tmp_path / "decisions.json").read_text(encoding="utf-8"))["systems"]
    for name, group in (("04_mistral_gemma_ensemble_st2", "st2_exp04"), ("05_mistral_gemma_ensemble_st3", "st3_exp05")):
        old = json.loads((ROOT / "experiments" / name / "decisions.json").read_text(encoding="utf-8"))
        for i, pair in enumerate(old["main_systems"]):
            new, dev = got[f"{group}_{i}"], old["dev"]["systems"][pair]
            assert all(run.e5.same(new[k], x) for k, x in old["arousal_shift"][pair].items())
            assert new["dev_cF1_without_shift"] == pytest.approx(dev["without_shift"]["cF1"], abs=1e-7)
            assert new["dev_cF1_shift_leave_one_review_out"] == pytest.approx(dev["shift_leave_one_review_out"]["cF1"], abs=1e-7)
