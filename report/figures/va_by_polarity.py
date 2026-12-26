"""Mean VA distance on the Russian test set by gold polarity: no shift, arousal shift, both shifts.

Reads only committed predictions and the official gold files. Usage:
    python va_by_polarity.py <st1_regression> <st23_ensemble> <st2_compact> <DimABSA2026>
"""
import json, sys
from math import hypot
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ST1, ST23, COMPACT, DATA = map(Path, sys.argv[1:5])
GOLD = DATA / "task-dataset/track_a"

def read(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    return {r["ID"]: next((v for v in r.values() if isinstance(v, list)), []) for r in rows}

def pairs(gold, pred, fields):
    """(gold VA, predicted VA) of the scored pairs; ambiguous duplicates are not matches."""
    key = lambda q: tuple(q[f].lower() for f in fields)
    va = lambda q: tuple(map(float, q["VA"].split("#")))
    out = []
    for i, items in gold.items():
        found = {}
        for q in pred[i]:
            found.setdefault(key(q), []).append(va(q))
        out += [(va(q), found[key(q)][0]) for q in items if len(found.get(key(q), [])) == 1]
    return out

def summary(ps, bv=0., ba=0.):
    clip = lambda x: min(9., max(1., x))
    res = {}
    for name, test in (("positive", lambda v: v >= 5), ("negative", lambda v: v < 5)):
        e = [(clip(pv - bv) - v, clip(pa - ba) - a) for (v, a), (pv, pa) in ps if test(v)]
        res[name] = {"n": len(e), "distance": sum(hypot(*x) for x in e) / len(e),
                     "rmse": (sum(x * x + y * y for x, y in e) / len(e)) ** .5,
                     "valence_error": sum(x for x, _ in e) / len(e), "arousal_error": sum(y for _, y in e) / len(e)}
    return res

g1 = read(GOLD / "subtask_1/rus/rus_restaurant_test_task1.jsonl")
g2 = read(GOLD / "subtask_2/rus/rus_restaurant_test_task2.jsonl")
r5 = next(ST1.glob("experiments/05*/runs/*/predictions")) / "ensemble_a/rus_restaurant"
r6 = next(ST1.glob("experiments/06*/runs/*/predictions")) / "ensemble_a/rus_restaurant"
st1 = [summary(pairs(g1, read(p), ["Aspect"])) for p in
       (r5 / "test_raw.jsonl", r5 / "test_shift.jsonl", r6 / "test_arousal_valence.jsonl")]
votes = next(ST23.glob("experiments/06*/predictions/test_st2_all.jsonl"))
dec = json.load(open(next(ST23.glob("experiments/07*/metrics.json"))))
ens_pairs = pairs(g2, read(votes), ["Aspect", "Opinion"])
BV, BA = 0.404, 1.001  # dev constants, experiments/07_*/report.md
st2 = [summary(ens_pairs, *b) for b in ((0, 0), (0, BA), (BV, BA))]
final = next(ST23.glob("experiments/07*/predictions/test_st2_all_va_shifted.jsonl"))
check = summary(pairs(g2, read(final), ["Aspect", "Opinion"]))
assert all(abs(check[k]["distance"] - st2[2][k]["distance"]) < .01 for k in check)
fp32 = next(COMPACT.glob("experiments/08*/predictions/fp32"))
compact = []
for mode in ("raw", "dev", "dev_va"):
    ps = []
    for seed in (143, 152, 167):
        p = fp32 / f"rus_{seed}_{mode}.jsonl"
        ps += pairs(g2, read(p if p.exists() else fp32 / f"rus_{seed}_dev.jsonl"), ["Aspect", "Opinion"])
    compact.append(summary(ps))

data = {"ST1, Qwen3-8B (ensemble A)": st1, "ST2, LLM ensemble": st2, "ST2, compact encoder": compact}
json.dump(data, open(HERE / "va_by_polarity.json", "w"), indent=1)

plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "font.size": 8,
                     "axes.formatter.use_mathtext": True, "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 3, figsize=(6.0, 1.65), sharey=True)
for ax, (title, steps) in zip(axes, data.items()):
    for name, color, marker in (("negative", "#f47230", "s"), ("positive", "#257de0", "o")):
        y = [s[name]["distance"] for s in steps]
        ax.plot(range(3), y, color=color, marker=marker, ms=4.5, lw=1.4, label=f"{name} aspects")
        for x in (0, 2):
            up = y[x] >= max(steps[x][k]["distance"] for k in ("negative", "positive"))
            ax.annotate(f"{y[x]:.2f}", (x, y[x]), textcoords="offset points", xytext=(0, 5 if up else -10),
                        ha="center", fontsize=7, color="#191919")
    ax.set_title(title, fontsize=8)
    ax.set_xticks(range(3), ["none", "A", "V+A"])
    ax.set_xlim(-.35, 2.35); ax.set_ylim(0, 2.3)
    ax.set_yticks([0, .5, 1, 1.5, 2])
    ax.grid(axis="y", color="#e4e4e4", lw=.5); ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#999999")
axes[0].set_ylabel("mean VA distance"); axes[1].set_xlabel("shift applied")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(.53, 1.04))
fig.tight_layout(rect=(0, 0, 1, .9), w_pad=1.2, pad=.2)
fig.savefig(HERE / "va_by_polarity.pdf")
