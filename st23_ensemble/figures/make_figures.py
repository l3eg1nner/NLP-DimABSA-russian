"""Figures of the direction README from the saved metrics, PNG and PDF. No GPU needed: python figures/make_figures.py

comparison_with_leader  cF1 with 95% intervals of the main systems and the best published results
ablation_steps          cF1 from one Mistral to the final system
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import plots  # noqa: E402

OUT = Path(__file__).resolve().parent
EXP = {p.name[:2]: p for p in (ROOT / "experiments").iterdir() if p.is_dir()}
METRICS = {k: json.loads((EXP[k] / "metrics.json").read_text(encoding="utf-8")) for k in ("04", "05", "06", "07", "09")}
LEADER = {2: {"PAI": 0.5793}, 3: {"PAI": 0.5599, "PALI": 0.5496}}


def comparison_with_leader():
    """One panel per subtask, all systems with the valence and arousal shift."""
    final, single = METRICS["07"]["test"]["groups"], METRICS["09"]["test"]["groups"]
    with plots._figure(9, 2.9, columns=2, sharey=True) as (fig, axes):
        for ax, t in zip(axes, (2, 3)):
            pair = final[f"st{t}_exp0{t + 2}"]["variants"]["both"]
            rows = [("Ensemble, 8 models", final[f"st{t}_all"]["variants"]["both"]), ("Mistral + Gemma", pair),
                    ("Mistral-24B", single[f"st{t}_single"]["both"])]
            for y, (_, x) in enumerate(rows):
                ax.plot([100 * x["ci_low"], 100 * x["ci_high"]], [y, y], color=plots.COLORS[0], lw=2, solid_capstyle="butt", zorder=2)
                ax.plot(100 * x["cF1"], y, marker="o", ms=8, color=plots.COLORS[0], mec="white", mew=1.2, zorder=3)
                ax.annotate(f"{100 * x['cF1']:.2f}", (100 * x["cF1"], y), xytext=(0, 9), textcoords="offset points", ha="center",
                            fontweight="bold", bbox=plots.BACKING | {"pad": 0.3})
            for name, value in LEADER[t].items():
                ax.axvline(100 * value, color=plots.INK, lw=1.2, ls=plots.DASH, zorder=1)
                left = name == "PALI"
                ax.annotate(f"{name} {100 * value:.2f}", (100 * value, 1), xycoords=("data", "axes fraction"), xytext=(-4 if left else 4, -2),
                            textcoords="offset points", ha="right" if left else "left", va="top", fontsize=9, bbox=plots.BACKING)
            ax.set_yticks(range(len(rows)), [label for label, _ in rows], color=plots.INK)
            ax.set(ylim=(len(rows) - 0.6, -0.95), xlim=(52, 67), xlabel="cF1 on test, %", title=f"Russian ST{t}")
            ax.tick_params(axis="y", length=0)
            ax.grid(axis="x")
    return fig


def ablation_steps():
    steps = ["one\nMistral", "Mistral +\nGemma", "eight\nmodels", "+ arousal\nshift", "+ valence\nshift"]
    series = {}
    for t in (2, 3):
        single = METRICS[f"0{t + 2}"]["test"]["systems"]
        final = METRICS["07"]["test"]["groups"]
        eight = final[f"st{t}_all"]["variants"]
        series[f"Russian ST{t}"] = [np.mean([single[m]["without_shift"]["cF1"] for m in ("M0", "M1")]),
                                    final[f"st{t}_exp0{t + 2}"]["variants"]["without_shift"]["cF1"],
                                    *(eight[v]["cF1"] for v in ("without_shift", "arousal", "both"))]
    for name, values in series.items():
        print(name, " → ".join(f"{100 * v:.2f}" for v in values))
    return plots.plot_steps(steps, series, {f"PAI, ST{t}": LEADER[t]["PAI"] for t in (2, 3)})


if __name__ == "__main__":
    for figure in (comparison_with_leader, ablation_steps):
        fig = figure()
        for ext, metadata in (("png", {"Software": None}), ("pdf", {"CreationDate": None})):
            fig.savefig(OUT / f"{figure.__name__}.{ext}", dpi=200, bbox_inches="tight", metadata=metadata)
