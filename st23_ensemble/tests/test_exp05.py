"""Experiment 05 (ST3): the rules on hand-made ST3 tuples and an end-to-end run on published ST3 answers in the format of the training notebook of experiment 05."""
import gzip
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from dimabsa.bootstrap import bootstrap_diff_counts, review_counts, review_weights
from dimabsa.data import load_gold, read_jsonl, records_to_dict
from dimabsa.evaluate import fast_cf1, matched_pairs
from dimabsa.shift import apply_arousal_shift, estimate_arousal_shift
from llm_sft.config import DIMABSA_COMMIT, RunConfig

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "05_mistral_gemma_ensemble_st3"
spec = importlib.util.spec_from_file_location("exp05_run", EXP / "run.py")
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)
CFG = json.loads((EXP / "config.json").read_text(encoding="utf-8"))


def answers(*lists):
    """Answers of one model to sentence r:1."""
    return [{"r:1": list(ts)} for ts in lists]


def t(a="еда", c="FOOD#QUALITY", o="вкусная", v=7.0, ar=6.0):
    return (a, c, o, v, ar)


# ---------- Configuration ----------
def test_config_follows_the_fixed_rules():
    s = CFG["systems"]
    assert {n: sum(x.values()) for n, x in s.items()} == {
        "M0": 15, "M1": 15, "G0": 15, "G1": 15, "M0+M1": 30, "M0+G0": 30, "M1+G1": 30, "M0+G1": 30, "M1+G0": 30}
    assert all(k == 15 for x in s.values() for k in x.values())
    assert CFG["main_pairs"] == ["M0+G0", "M1+G1"] and CFG["extra_pairs"] == ["M0+G1", "M1+G0"]
    assert CFG["two_mistral"] == "M0+M1" and CFG["shift_min_se_ratio"] == 3
    assert CFG["subtask"] == 3 and CFG["run_requirements"]["subtask"] == 3
    assert CFG["run_requirements"]["experiment"] == "05_st3_train_only"
    assert {r: x["gen_seed"] for r, x in CFG["runs"].items()} == {"M0": 300, "M1": 301, "G0": 400, "G1": 401}
    assert all(x["n_samples"] == 15 for x in CFG["runs"].values())
    assert CFG["target_percent"] == 55.99 and CFG["second_place_percent"] == 54.96
    assert CFG["runs_dir"] == "experiments/05_mistral_gemma_ensemble_st3/runs"


def test_gen_seeds_do_not_clash_with_earlier_experiments():
    taken = {0, 100, 101, 200, 201}  # experiments 02 and 03
    seeds = [x["gen_seed"] for x in CFG["runs"].values()]
    assert len(set(seeds)) == 4 and not set(seeds) & taken


def test_run_names_and_disk_paths_differ_from_st2():
    for x in CFG["runs"].values():
        cfg = RunConfig(**{k: v for k, v in CFG["run_requirements"].items()}, model_key=x["model_key"], seed=x["seed"],
                        gen_seed=x["gen_seed"], n_samples=x["n_samples"], eval_splits=["dev", "test"])
        assert "_st3_train_only_" in cfg.run_name and cfg.remote_root.startswith("nlp-project-DimABSA/05_st3_train_only/")
        st2 = RunConfig(experiment="03_train_only_st2", model_key=x["model_key"], seed=x["seed"], subtask=2,
                        data_mode="train_only", eval_splits=["dev", "test"])
        assert cfg.remote_root != st2.remote_root and cfg.run_dir != st2.run_dir


# ---------- Voting ----------
@pytest.mark.parametrize("members, yes, kept", [
    ({"M0": 15}, 8, True), ({"M0": 15}, 7, False), ({"M0": 15, "G0": 15}, 16, True), ({"M0": 15, "G0": 15}, 15, False)])
def test_strict_majority_with_empty_answers_in_denominator(members, yes, kept):
    pool = {}
    left = yes
    for m, n in members.items():
        k = min(left, n)
        pool[m] = answers(*[[t()]] * k, *[[]] * (n - k))
        left -= k
    assert bool(run.build_system(members, pool)["r:1"]) is kept


def test_key_is_aspect_category_opinion():
    # Same aspect and opinion, different categories: these are different tuples, and neither gets 8 votes.
    m = answers(*[[t(c="FOOD#QUALITY")]] * 7, *[[t(c="FOOD#STYLE_OPTIONS")]] * 7, [], [])[:15]
    assert run.build_system({"M0": 15}, {"M0": m})["r:1"] == []
    m = answers(*[[t(c="FOOD#QUALITY")]] * 8, *[[t(c="FOOD#STYLE_OPTIONS")]] * 7)
    assert run.build_system({"M0": 15}, {"M0": m})["r:1"] == [t(c="FOOD#QUALITY")]


def test_case_of_category_aspect_and_opinion_is_ignored():
    # 5 votes for "Еда, food#quality", 6 votes for "еда, FOOD#QUALITY, Вкусная" from Mistral, 5 from Gemma: 16 of 30 in total.
    m = answers(*[[t("Еда", "food#quality", v=8.0)]] * 5, *[[t(o="Вкусная", v=6.0)]] * 6, *[[]] * 4)
    g = answers(*[[t(v=4.0)]] * 5, *[[]] * 10)
    members = {"M0": 15, "G0": 15}
    pred = run.build_system(members, {"M0": m, "G0": g})["r:1"]
    assert [p[:3] for p in pred] == [("Еда", "food#quality", "вкусная")]  # spelling of the first answer
    assert pred[0][3] == pytest.approx((5 * 8 + 6 * 6 + 5 * 4) / 16)
    assert run.build_system(members, {"M0": m, "G0": g}, ignore_case=False)["r:1"] == []
    with pytest.raises(ValueError, match="Fewer"):
        run.build_system({"G0": 30}, {"G0": g})


def test_va_clipped_and_official_order_of_fields():
    pred = run.build_system({"M0": 15}, {"M0": answers(*[[t(v=9.5, ar=0.5)]] * 15)})
    assert pred["r:1"] == [t(v=9.0, ar=1.0)]
    rec = run.to_records(pred, 3)[0]
    assert rec == {"ID": "r:1", "Quadruplet": [{"Aspect": "еда", "Category": "FOOD#QUALITY", "Opinion": "вкусная", "VA": "9.00#1.00"}]}


def test_matching_ignores_case_of_category_like_the_official_script():
    gold = {"r:1": [t()]}
    assert len(matched_pairs([t(c="food#quality")], gold["r:1"])) == 1
    assert matched_pairs([t(c="FOOD#PRICES")], gold["r:1"]) == []


# ---------- Shift ----------
def test_shift_constant_and_leave_one_review_out():
    gold = {"a:1": [t(ar=5.0)], "b:1": [t(ar=5.0)], "c:1": [t(ar=5.0)]}
    pred = {"a:1": [t(ar=6.0)], "b:1": [t(ar=7.0)], "c:1": [t(ar=8.0), t("лишний")]}
    assert estimate_arousal_shift(pred, gold, 3, n_boot=200)["b"] == pytest.approx(2.0)
    loo = run.loo_shifted(pred, gold, 3)
    # b without review a = (2+3)/2, b without b = (1+3)/2, b without c = (1+2)/2
    assert [loo[s][0][4] for s in gold] == pytest.approx([3.5, 5.0, 6.5])
    assert loo["c:1"][1][4] == pytest.approx(4.5)  # unmatched tuples are shifted too
    assert all(x[:4] == y[:4] for s in pred for x, y in zip(pred[s], loo[s]))  # category and valence do not change


def test_wrong_category_is_not_used_for_the_shift():
    gold = {"a:1": [t(ar=5.0)], "b:1": [t(ar=5.0)]}
    pred = {"a:1": [t(ar=6.0)], "b:1": [t(c="SERVICE#GENERAL", ar=9.0)]}
    e = estimate_arousal_shift(pred, gold, 3, n_boot=50)
    assert e["b"] == pytest.approx(1.0) and e["n_pairs"] == 1


def test_three_se_rule_is_strict():
    assert run.shift_passes(-0.61, 0.2, 3) and run.shift_passes(0.61, 0.2, 3)
    assert not run.shift_passes(0.75, 0.25, 3)  # exactly three SE
    assert not run.shift_passes(5.0, float("inf"), 3)


# ---------- Bootstrap ----------
def toy_corpus(n=12):
    rng = np.random.default_rng(0)
    gold = {f"{i}:1": [t(v=6.0, ar=5.0), t("сервис", "SERVICE#GENERAL", "хороший", 7.0, 6.0)] for i in range(n)}

    def system(p):
        return {s: [x[:3] + (x[3], min(9.0, x[4] + 1 + rng.normal() / 3)) for x in g if rng.random() < p] or [t("мимо")]
                for s, g in gold.items()}
    return gold, [system(p) for p in (0.9, 0.5, 0.7)]


def test_difference_averages_inside_each_resample():
    gold, (a, b, c) = toy_corpus()
    counts = [review_counts(p, gold) for p in (a, b, c)]
    w = review_weights(len(gold), 500, 7)
    s = run.Scores({k: fast_cf1(p, gold) for k, p in zip("abc", (a, b, c))}, {k: run.boot_cf1(x, w) for k, x in zip("abc", counts)})
    got = run.difference(s, ["a", "b"], s, ["c"])
    want = bootstrap_diff_counts(counts[2], np.stack(counts[:2]), n_boot=500, seed=7)
    assert [got[k] for k in ("diff", "ci_low", "ci_high")] == pytest.approx([want[k] for k in ("diff", "ci_low", "ci_high")])


def test_shifted_bootstrap_uses_its_own_b_in_each_resample():
    gold, (a, *_) = toy_corpus()
    b = np.array([0.0, 0.7, 1.3])
    got = run.boot_cf1_shifted(a, gold, np.ones((3, len(gold))), b)
    assert got == pytest.approx([fast_cf1(apply_arousal_shift(a, x), gold) for x in b], abs=1e-6)


# ---------- Rejection of Gemma ----------
@pytest.mark.parametrize("highs, rejected", [((-0.01, -0.02), True), ((-0.01, 0.001), False), ((0.0, -0.01), False)])
def test_gemma_rejected_only_if_both_intervals_below_zero(highs, rejected):
    assert run.gemma_rejected([{"ci_low": -0.5, "ci_high": h} for h in highs]) is rejected


def decide_toy(gemma_good):
    """All systems are equal except the two main pairs: with a good Gemma the pair equals gold, with a bad one it loses tuples."""
    gold = {f"{i}:1": [t(ar=5.0), t("сервис", "SERVICE#GENERAL", "хороший", 7.0, 5.0)] for i in range(10)}
    one = {s: [g[0][:4] + (6.0 if i % 2 else 5.8,)] for i, (s, g) in enumerate(gold.items())}
    worse = {s: one[s] if s in ("0:1", "1:1", "2:1") else [] for s in gold}
    preds = {n: one for n in CFG["systems"]}
    for p, good in zip(CFG["main_pairs"], gemma_good):
        preds[p] = gold if good else worse
    return run.decide({**CFG, "n_boot": 300}, preds, gold)


def test_decide_main_system():
    d = decide_toy((False, False))
    assert d["gemma"]["rejected"] is True and d["main_systems"] == ["M0+M1"]
    d = decide_toy((False, True))
    assert d["gemma"]["rejected"] is False and d["main_systems"] == ["M0+G0", "M1+G1"]
    assert d["arousal_shift"]["M0+M1"]["b"] == pytest.approx(0.9) and d["arousal_shift"]["M0+M1"]["apply"] is True
    assert d["arousal_shift"]["M1+G1"]["b"] == 0 and d["arousal_shift"]["M1+G1"]["apply"] is False
    assert {r["kind"] for r in d["dev"]["comparisons"]} == {"two_mistral", "mistral_15"}


def test_comparisons_without_thirty_answer_systems():
    s = run.Scores({n: i / 100 for i, n in enumerate(CFG["systems"])}, {n: np.full(5, i / 100) for i, n in enumerate(CFG["systems"])})
    rows = run.comparisons(CFG, {"without_shift": (s, s)})
    assert [(r["new"], r["kind"]) for r in rows][:2] == [(["M0+G0", "M1+G1"], "two_mistral"), (["M0+G0", "M1+G1"], "mistral_15")]
    assert rows[1]["base"] == ["M0", "M1"]
    last = rows[-1]
    assert last["new"] == ["M0+M1"] and last["base"] == ["M0", "M1"] and len(rows) == 2 + 4 * 2 + 1


# ---------- Diagnostics ----------
def test_category_diagnostic_by_hand():
    gold = {"a:1": [t(), t("сервис", "SERVICE#GENERAL", "быстрый"), t("зал", "AMBIENCE#GENERAL", "уютный")]}
    pred = {"a:1": [t(c="food#quality"), t("сервис", "RESTAURANT#GENERAL", "быстрый"), t("мимо", "FOOD#PRICES", "x"),
                    t("зал", "GENERAL", "уютный")]}
    d = run.category_diagnostic(pred, gold)
    assert d == {"n_pred": 4, "n_pair_matched": 3, "n_category_correct": 1, "category_accuracy": pytest.approx(1 / 3),
                 "n_invalid_category": 1}
    assert run.category_diagnostic({"a:1": []}, gold)["category_accuracy"] is None


def test_polarity_worse_counts_pairs_that_lost_va_quality():
    gold = {"a:1": [t(v=6.0, ar=5.0), t("сервис", v=6.0, ar=7.0), t("цена", v=3.0, ar=5.0), t("зал", v=3.0, ar=4.0)]}
    pred = {"a:1": [t(v=6.0, ar=6.0), t("сервис", v=6.0, ar=7.0), t("цена", v=3.0, ar=5.0), t("зал", v=3.0, ar=5.5)]}
    d = run.polarity_worse(pred, apply_arousal_shift(pred, 1.0), gold)
    assert d["positive"] == {"n_pairs": 2, "n_worse": 1, "share_worse": 0.5}
    assert d["negative"] == {"n_pairs": 2, "n_worse": 1, "share_worse": 0.5}


# ---------- Reading of runs ----------
MINI = {**CFG, "n_sentences": {"dev": 2, "test": 3}}
RECIPE = {k: v for k, v in RunConfig().to_dict().items() if k in (*run.SHARED_TRAIN, *run.SHARED_GENERATION, "warmup_steps")}


def write_run(folder: Path, role: str, rows: dict, zipped=True, meta=None, **over) -> Path:
    """A folder or an archive with the structure produced by runner.pack_results. rows: parsed answers for dev and test."""
    cfg = {**RECIPE, **CFG["run_requirements"], **CFG["runs"][role], **over}
    stage = folder / (f"{cfg['model_key']}_rus-restaurant_st{cfg['subtask']}_{cfg['data_mode']}_seed{cfg['seed']}"
                      + ("_smoke" if cfg["smoke_test"] else "") + "_results")
    res = stage / f"results_genseed{cfg['gen_seed']}"
    res.mkdir(parents=True)
    for p in (stage / "config.json", res / "config.json"):
        p.write_text(json.dumps(cfg), encoding="utf-8")
    identity = {k: cfg[k] for k in ("model_key", "seed", "data_mode", "smoke_test", "epochs", "subtask", "lang", "domain",
                                    "backend", "lora_r", "lora_alpha", "learning_rate", "effective_batch", "warmup_steps")}
    identity["data_commit"] = DIMABSA_COMMIT
    (stage / "train_meta.json").write_text(json.dumps({"identity": {**identity, **(meta or {})}}), encoding="utf-8")
    for split, lines in rows.items():
        (res / f"parsed_answers_{split}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in lines), encoding="utf-8")
    if not zipped:
        return stage
    archive = shutil.make_archive(str(stage), "zip", folder, stage.name)
    shutil.rmtree(stage)
    return Path(archive)


def mini_rows(role, n=15):
    return {s: [{"id": f"{i}:1", "sample": k, "tuples": [[role, "FOOD#QUALITY", "x", 5.0, 5.0]], "dropped": []}
                for i in range(MINI["n_sentences"][s]) for k in range(n)] for s in ("dev", "test")}


def mini_runs(folder, skip=(), **kw):
    for role in CFG["runs"]:
        if role not in skip:
            write_run(folder, role, mini_rows(role), **kw)


def test_find_runs_zip_folder_and_gz_give_same_hashes(tmp_path):
    a, b = tmp_path / "zip", tmp_path / "dir"
    mini_runs(a)
    mini_runs(b, zipped=False)
    old = next(b.glob("gemma*seed1*"))
    big = next(old.glob("results_*/parsed_answers_test.jsonl"))
    Path(f"{big}.gz").write_bytes(gzip.compress(big.read_bytes()))
    big.unlink()
    (files, info), (_, info_dir) = run.find_runs(a, MINI), run.find_runs(b, MINI)
    assert list(files) == ["M0", "M1", "G0", "G1"] and info == info_dir
    assert {r: x["gen_seed"] for r, x in info.items()} == {"M0": 300, "M1": 301, "G0": 400, "G1": 401}


def test_missing_runs_are_listed(tmp_path):
    mini_runs(tmp_path, skip=("M1", "G1"))
    with pytest.raises(SystemExit) as e:
        run.find_runs(tmp_path, MINI)
    text = str(e.value)
    assert "Runs found: G0, M0" in text and "M1: mistral-small-3.2-24b, training seed 1, 15 answers" in text


@pytest.mark.parametrize("change, message", [
    ({"subtask": 2}, "subtask = 2, expected 3"), ({"experiment": "03_train_only_st2"}, "experiment = '03_train_only_st2'"),
    ({"gen_seed": 201}, "gen_seed = 201, expected 401"), ({"smoke_test": True}, "smoke_test = True"),
    ({"data_mode": "train_dev"}, "data_mode = 'train_dev'"), ({"n_samples": 30}, "n_samples = 30"),
    ({"max_model_len": 1024}, "max_model_len = 1024, expected 1280"),
    ({"meta": {"subtask": 2}}, "subtask = 2 in the trained adapter")])
def test_wrong_run_is_rejected(tmp_path, change, message):
    mini_runs(tmp_path, skip=("G1",))
    write_run(tmp_path, "G1", mini_rows("G1"), **change)
    with pytest.raises(SystemExit, match=message):
        run.find_runs(tmp_path, MINI)


def test_incomplete_test_is_found_without_parsing_it(tmp_path):
    mini_runs(tmp_path, skip=("G1",))
    rows = mini_rows("G1")
    rows["test"].pop()
    write_run(tmp_path, "G1", rows)
    with pytest.raises(SystemExit, match="test: 44 answers, expected 45"):
        run.find_runs(tmp_path, MINI)


def test_dependent_runs_are_rejected(tmp_path):
    mini_runs(tmp_path, skip=("G1",))
    write_run(tmp_path, "G1", mini_rows("G0"))
    with pytest.raises(SystemExit, match="G0 and G1 have identical answers"):
        run.find_runs(tmp_path, MINI)


def test_answers_check_quotes_but_not_category(tmp_path):
    records = [{"ID": f"{i}:1", "Text": "M0 was x"} for i in range(2)]
    rows = [{"id": f"{i}:1", "sample": k, "tuples": [["M0", "FOOD#QUALITY", "x", 5.0, float(k)]]} for i in range(2) for k in (2, 0, 1)]
    files = run.RunFiles(write_run(tmp_path / "ok", "M0", {"dev": rows}))
    got = run.load_answers(files, "dev", 3, records, 3)
    assert [a["1:1"][0][4] for a in got] == [0.0, 1.0, 2.0]  # ordered by answer number; the text does not contain the categories
    for name, bad, message in (
            ("dup", rows[:-1] + rows[:1], "is repeated"), ("few", rows[:-1], "missing answers 1, unexpected 0"),
            ("aspect", rows[:-1] + [{**rows[-1], "tuples": [["none", "FOOD#QUALITY", "x", 5.0, 5.0]]}], "inexact quote"),
            ("opinion", rows[:-1] + [{**rows[-1], "tuples": [["M0", "FOOD#QUALITY", "none", 5.0, 5.0]]}], "inexact quote"),
            ("st2", rows[:-1] + [{**rows[-1], "tuples": [["M0", "x", 5.0, 5.0]]}], "without 5 fields")):
        files = run.RunFiles(write_run(tmp_path / name, "M0", {"dev": bad}))
        with pytest.raises(SystemExit, match=message):
            run.load_answers(files, "dev", 3, records, 3)


def test_test_step_needs_decisions(tmp_path):
    with pytest.raises(SystemExit, match="run `run.py dev` first"):
        run.main(["test", "--out", str(tmp_path)])


def test_shared_fields_exist_in_run_config():
    assert set(run.SHARED_TRAIN) <= RunConfig().train_identity().keys()
    assert set(run.SHARED_GENERATION) <= RunConfig().gen_identity("x").keys()
    assert set(CFG["run_requirements"]) <= RunConfig().to_dict().keys()


# ---------- End-to-end run ----------
NAMES = {"M": "unsloth_Mistral-Small-3.2-24B-Instruct-2506-bnb-4bit", "G": "unsloth_gemma-3-27b-it-bnb-4bit",
         "Q": "unsloth_Qwen3-32B-bnb-4bit"}


def published(split, model, seed=0, guidance="no"):
    base = ROOT.parent / "external/nchellwig-dimabsa/results"
    base = base / ("results_dev-train" if split == "dev" else f"results_test-train_dev/{seed}") / NAMES[model]
    return [records_to_dict(read_jsonl(base / f"3_rus_restaurant_0_temp0.8_{guidance}_guidance_run{i}.jsonl"), 3) for i in range(15)]


@pytest.fixture(scope="module")
def published_runs(official, tmp_path_factory):
    """Published ST3 answers in the format of the training notebook of experiment 05. Dev answers of Mistral do not exist and are replaced by Qwen: the dev numbers mean nothing."""
    if not (ROOT.parent / "external/nchellwig-dimabsa/results").is_dir():
        pytest.skip("external/nchellwig-dimabsa not found, see README.md")
    folder = tmp_path_factory.mktemp("runs")
    parts = {"M0": (published("dev", "Q"), published("test", "M", 0)),
             "M1": (published("dev", "Q", guidance="with"), published("test", "M", 2)),
             "G0": (published("dev", "G"), published("test", "G", 0)),
             "G1": (published("dev", "G", guidance="with"), published("test", "G", 1))}
    for role, (dev, test) in parts.items():
        rows = {s: [{"id": i, "sample": k, "tuples": a[i], "dropped": []} for i in x[0] for k, a in enumerate(x)]
                for s, x in (("dev", dev), ("test", test))}
        write_run(folder, role, rows)
    return folder


@pytest.fixture
def quick_config(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({**CFG, "n_boot": 1000}, ensure_ascii=False), encoding="utf-8")
    return path


def snapshot(folder):
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def test_end_to_end_on_published_answers(published_runs, quick_config, official, tmp_path):
    out = tmp_path / "out"
    args = ["--runs", str(published_runs), "--config", str(quick_config), "--out", str(out)]
    run.main(["dev", *args])
    assert [p.name for p in out.iterdir()] == ["decisions.json"]
    run.main(["test", *args])
    first = snapshot(out)
    m = json.loads(first["metrics.json"])
    systems = m["test"]["systems"]
    # References from experiment 01 (published answers, case-sensitive voting of the authors): Mistral seed 0, Gemma seed 0.
    assert round(100 * systems["M0"]["case_sensitive_without_shift_cF1"], 2) == 52.85
    assert round(100 * systems["G0"]["case_sensitive_without_shift_cF1"], 2) == 51.08
    assert round(100 * systems["M0"]["without_shift"]["cF1"], 2) == 52.85  # the same for Mistral when case is ignored
    b, d = m["decisions"]["arousal_shift"], json.loads(first["decisions.json"])
    assert b == d["arousal_shift"]
    pair = [systems[p]["final"]["cF1"] for p in CFG["main_pairs"]]
    assert m["test"]["main"]["final"]["cF1"] == pytest.approx(np.mean(pair))
    gold = records_to_dict(load_gold(official["track_a"], 3, "rus", "restaurant", "test"), 3)
    for state, name in (("without_shift", "test_M0+G0"), ("final", "test_M0+G0_shifted" if b["M0+G0"]["apply"] else "test_M0+G0")):
        saved = records_to_dict(read_jsonl(out / "predictions" / f"{name}.jsonl"), 3)
        assert fast_cf1(saved, gold) == pytest.approx(systems["M0+G0"][state]["cF1"], abs=1e-8)
    cat = m["post_test_diagnostics"]["category"]
    assert set(cat) == set(CFG["systems"]) and 0.8 < cat["M0"]["category_accuracy"] <= 1
    report = first["report.md"].decode()
    assert report.startswith("# 05. Mistral + Gemma ensemble, ST3") and "## Category" in report
    assert "PALI" in report and "x30" not in report

    run.main(["dev", *args])
    run.main(["test", *args])
    assert snapshot(out) == first

    path = out / "decisions.json"
    d["arousal_shift"]["M0+G0"]["b"] += 0.1
    path.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(SystemExit, match="edited by hand"):
        run.main(["test", *args])
    with pytest.raises(SystemExit, match="not overwriting"):
        run.main(["dev", *args])
    path.write_bytes(first["decisions.json"])
    quick_config.write_text(json.dumps({**CFG, "n_boot": 999}), encoding="utf-8")
    with pytest.raises(SystemExit, match="config_sha256"):
        run.main(["test", *args])


def test_dev_step_does_not_parse_test(published_runs, quick_config, tmp_path, monkeypatch):
    """Garbage with the same number of lines instead of test answers, test gold cannot be opened: the decisions stay the same."""
    runs, real = tmp_path / "runs", run.load_gold
    for archive in published_runs.glob("*.zip"):
        shutil.unpack_archive(archive, runs)
    monkeypatch.setattr(run, "load_gold", lambda *a: pytest.fail("the dev step opened test") if a[-1] == "test" else real(*a))
    out = {}
    for name in ("good", "garbage"):
        if name == "garbage":
            for path in runs.glob("*/results_*/parsed_answers_test.jsonl"):
                path.write_text(f"not JSON {path}\n" * len(path.read_text(encoding="utf-8").splitlines()), encoding="utf-8")
        run.main(["dev", "--runs", str(runs), "--config", str(quick_config), "--out", str(tmp_path / name)])
        out[name] = json.loads((tmp_path / name / "decisions.json").read_text(encoding="utf-8"))
    a, b = out["good"].pop("inputs"), out["garbage"].pop("inputs")
    assert a != b and out["good"] == out["garbage"]
    with pytest.raises(SystemExit, match="parsed_answers_test"):
        shutil.copy(tmp_path / "good/decisions.json", tmp_path / "garbage/decisions.json")
        run.main(["test", "--runs", str(runs), "--config", str(quick_config), "--out", str(tmp_path / "garbage")])
