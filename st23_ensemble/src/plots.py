"""Figures for the experiment reports: matplotlib and numpy.

Every function returns a figure closed in pyplot, so a notebook shows it exactly once
if it is the last line of a cell. Fractions (cF1 etc.) are passed as 0 to 1 and plotted in percent.
Series differ not only in colour but also in marker shape or order.
"""
from __future__ import annotations

from contextlib import contextmanager

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLORS, MARKERS = ("#257de0", "#f47230", "#00b894"), ("o", "s", "^")  # checked for distinguishability, keep the order
HEAT = LinearSegmentedColormap.from_list("heat", ["#f2f7fd", "#84b9f3", "#257de0", "#0f4a96"])  # magnitude: a single hue
DASH = (0, (4, 3))
BACKING = {"facecolor": "white", "edgecolor": "none", "pad": 1.5}  # backing so that lines do not run through text
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "figure.dpi": 120,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": AXIS, "axes.labelcolor": MUTED, "axes.titlesize": 11, "axes.titlelocation": "left", "axes.titlepad": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": MUTED, "ytick.labelcolor": MUTED, "legend.frameon": False,
}


@contextmanager
def _figure(width: float, height: float, columns: int = 1, **kw):
    """A figure and its axes: one, or a row of axes if columns > 1."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(1, columns, figsize=(width, height), layout="constrained", **kw)
        try:
            yield fig, ax
        finally:
            plt.close(fig)


def _check_series(series: dict) -> None:
    if not 1 <= len(series) <= len(COLORS):
        raise ValueError(f"There must be 1 to {len(COLORS)} series, got {len(series)}")


def plot_loss(history: list[dict], steps_per_epoch: float, val_history: list[dict] | None = None) -> Figure:
    """Training loss by step, mean per epoch, epoch boundaries and, if given, the loss on dev.

    history — [{"step", "loss", "grad_norm", "lr"}], val_history — [{"step", "loss"}]. Steps are counted from 1.
    """
    if not history or steps_per_epoch <= 0:
        raise ValueError("A non-empty history is required, and steps_per_epoch > 0")
    step, loss = (np.array([h[k] for h in history], dtype=float) for k in ("step", "loss"))
    epoch = np.ceil(step / steps_per_epoch - 1e-9).astype(int)  # a step on the boundary belongs to the epoch that has just ended
    with _figure(8.5, 4.2) as (fig, ax):
        ax.plot(step, loss, color="#84b9f3", lw=1, label="training, every step")
        for i, e in enumerate(np.unique(epoch)):
            x, mean = step[epoch == e], loss[epoch == e].mean()
            ax.plot([x[0] - 1, x[-1]], [mean, mean], color="#0f4a96", lw=2.5, solid_capstyle="butt",
                    label="training, epoch mean" if i == 0 else None)
            ax.annotate(f"epoch {e}\nmean {mean:.3f}", ((x[0] - 1 + x[-1]) / 2, 1), xycoords=("data", "axes fraction"), xytext=(0, -4),
                        textcoords="offset points", ha="center", va="top", color=MUTED, bbox=BACKING)
            if i:
                ax.axvline(x[0] - 1, color=AXIS, lw=0.8, zorder=0)
        if val_history:
            ax.plot([v["step"] for v in val_history], [v["loss"] for v in val_history], color=COLORS[1], lw=2, marker="s",
                    ms=7, mec="white", mew=1.2, label="dev", zorder=4)
        top = max([loss.max()] + [v["loss"] for v in val_history or []])
        ax.set(xlim=(step[0] - 1, step[-1] * 1.01), ylim=(0, top * 1.25), xlabel="training step", ylabel="loss",
               title="Training loss" + (" and dev loss" if val_history else ""))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="y")
        fig.legend(loc="outside lower center", ncols=3)
    return fig


def plot_votes(curves: dict[str, dict]) -> Figure:
    """cF1 by the number of voting answers. curves: {series: {number of answers: {"mean", "sd"}}}, sd = 0 is not drawn."""
    _check_series(curves)
    with _figure(7, 4.2) as (fig, ax):
        counts = sorted({int(k) for c in curves.values() for k in c})
        shift = 0.015 * (counts[-1] - counts[0])
        for i, (name, curve) in enumerate(curves.items()):
            n = sorted(curve, key=int)
            x = np.array([int(k) for k in n]) + shift * (i - (len(curves) - 1) / 2)
            y, sd = (np.array([100 * curve[k][key] for k in n]) for key in ("mean", "sd"))
            ax.plot(x, y, color=COLORS[i], lw=2, marker=MARKERS[i], ms=8, mec="white", mew=1.2, label=name, zorder=3)
            has_sd = sd > 0
            ax.errorbar(x[has_sd], y[has_sd], sd[has_sd], fmt="none", ecolor=COLORS[i], elinewidth=1.3, capsize=4, zorder=2)
            ax.annotate(f"{y[-1]:.2f}", (x[-1], y[-1]), xytext=(9, 0), textcoords="offset points", va="center")
        ax.set(xticks=counts, xlabel="number of voting answers", ylabel="cF1, %", title="cF1 by the number of answers, mean ± SD")
        ax.margins(x=0.12)
        ax.grid(axis="y")
        ax.legend(loc="lower right")
    return fig


def plot_intervals(rows: list[dict], reference: tuple[str, float] | None = None, diagnostic_note: str = "") -> Figure:
    """cF1 of systems with intervals, top to bottom in the order of rows.

    rows — [{"label", "value", "ci": (low, high), "diagnostic": bool}]; diagnostics are grey with an open marker
    and separated by a line with the caption diagnostic_note; these rows must come last. reference: (label, value).
    """
    flags = [bool(r.get("diagnostic")) for r in rows]
    n_main = flags.count(False)
    if not rows or flags != sorted(flags) or n_main > len(COLORS):
        raise ValueError(f"Rows are required, diagnostics last, the others at most {len(COLORS)}")
    gap = 0.6 if 0 < n_main < len(rows) else 0  # space for the group caption
    ys = [i + gap * flag for i, flag in enumerate(flags)]
    with _figure(8.5, 1.5 + 0.55 * (len(rows) + gap)) as (fig, ax):
        for i, (y, r) in enumerate(zip(ys, rows)):
            value, (low, high) = 100 * r["value"], (100 * v for v in r["ci"])
            color, marker = (MUTED, "D") if flags[i] else (COLORS[i], MARKERS[i])
            ax.plot([low, high], [y, y], color=color, lw=2, solid_capstyle="butt", zorder=2)
            ax.plot(value, y, marker=marker, ms=8, mfc="white" if flags[i] else color, mec=color if flags[i] else "white",
                    mew=1.6 if flags[i] else 1.2, zorder=3)
            ax.annotate(f"{value:.2f}", (1, y), xycoords=("axes fraction", "data"), xytext=(6, 0), textcoords="offset points",
                        va="center")
        if gap:
            ax.axhline(n_main - 0.4, color=AXIS, lw=0.8)
            ax.annotate(diagnostic_note, (0, n_main - 0.4), xycoords=("axes fraction", "data"), xytext=(4, -4),
                        textcoords="offset points", va="top", color=MUTED, fontsize=9, bbox=BACKING)
        if reference:
            name, value = reference
            ax.axvline(100 * value, color=INK, lw=1.3, ls=DASH, zorder=1)
            ax.annotate(f"{name} {100 * value:.2f}", (100 * value, 1), xycoords=("data", "axes fraction"), xytext=(5, -2),
                        textcoords="offset points", va="top")
        ax.set(ylim=(ys[-1] + 0.5, -0.8), xlabel="cF1, %", title="cF1 and 95% interval")
        ax.set_yticks(ys, [r["label"] for r in rows], color=INK)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x")
    return fig


def plot_error_gains(series: dict[str, dict[str, float]]) -> Figure:
    """cF1 gain if only one type of error is fixed: {series: {type: gain}}. Types are ordered by the first series."""
    _check_series(series)
    names, first = list(series), next(iter(series.values()))
    kinds = sorted(first, key=first.get, reverse=True)
    height = 0.7 / len(names)
    with _figure(8.5, 1.4 + 0.5 * len(kinds)) as (fig, ax):
        for i, name in enumerate(names):
            y = np.arange(len(kinds)) + height * (i - (len(names) - 1) / 2)
            values = [100 * series[name][k] for k in kinds]
            bars = ax.barh(y, values, height=height * 0.88, color=COLORS[i], label=name)
            ax.bar_label(bars, fmt="+%.1f", padding=4, fontsize=9, color=INK)
        ax.set_yticks(range(len(kinds)), kinds, color=INK)
        ax.tick_params(axis="y", length=0)
        ax.invert_yaxis()
        ax.set(xlabel="cF1 gain, points", title="cF1 gain if only this type of error is fixed")
        ax.margins(x=0.08)
        ax.grid(axis="x")
        if len(names) > 1:
            ax.legend(loc="lower right", title="top to bottom in each pair", alignment="left")
    return fig


# ---------- Analysis of experiments 03–05 (analysis.ipynb) ----------
def _rows_axis(ax, labels: list[str], bold: set[int] = frozenset()) -> None:
    """Row labels on the left, the first row on top."""
    ax.set_yticks(range(len(labels)), labels, color=INK)
    for i in bold:
        ax.get_yticklabels()[i].set_fontweight("bold")
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.grid(axis="x")


def _series_legend(fig, names: list[str], extra: list | None = None) -> None:
    handles = [Line2D([], [], color=COLORS[i], marker=MARKERS[i], ls="", ms=8, mec="white", label=n) for i, n in enumerate(names)]
    if len(handles) > 1 or extra:
        fig.legend(handles=handles + (extra or []), loc="outside lower center", ncols=4)


def _vertical_references(ax, references: dict[str, float]) -> None:
    """Dashed references; labels above the axes: the leftmost one to the left of its line, the others to the right."""
    names = sorted(references, key=references.get)
    for i, name in enumerate(names):
        x, left = 100 * references[name], i == 0 and len(names) > 1
        ax.axvline(x, color=INK, lw=1.2, ls=DASH, zorder=1)
        ax.annotate(f"{name} {x:.2f}", (x, 1), xycoords=("data", "axes fraction"), xytext=(-4 if left else 4, 3),
                    textcoords="offset points", ha="right" if left else "left", va="bottom", fontsize=9)


def plot_epoch_losses(runs: dict[str, dict[str, list[float]]]) -> Figure:
    """Loss on train (epoch mean) and on dev (after the epoch), one panel per model. runs: {model: {"train", "dev"}}."""
    with _figure(2.4 * len(runs) + 0.6, 3.3, len(runs), sharey=True, squeeze=False) as (fig, axes):
        for ax, (name, run) in zip(axes[0], runs.items()):
            for i, key in enumerate(("train", "dev")):
                y = np.array(run[key])
                ax.plot(range(1, len(y) + 1), y, color=COLORS[i], marker=MARKERS[i], lw=2, ms=7, mec="white", mew=1.2)
            best = int(np.argmin(run["dev"]))
            for k in {best, len(run["dev"]) - 1}:
                below = run["train"][k] > run["dev"][k]  # keeps the number off the training curve
                ax.annotate(f"{run['dev'][k]:.2f}", (k + 1, run["dev"][k]), xytext=(0, -14 if below else 7), textcoords="offset points",
                            ha="center", fontsize=9)
            ax.set(title=name, xlabel="epoch", xticks=range(1, len(run["dev"]) + 1), ylim=(0, None))
            ax.grid(axis="y")
        axes[0, 0].set_ylim(0, 1.12 * max(max(r["train"] + r["dev"]) for r in runs.values()))
        axes[0, 0].set_ylabel("loss per token")
        _series_legend(fig, ["training, epoch mean", "dev, after the epoch"])
    return fig


def plot_systems(rows: list[dict], references: dict[str, float] | None = None, title: str = "cF1 on test and 95% interval") -> Figure:
    """cF1 of systems in one or several states, top to bottom in the order of rows.

    rows — [{"label", "values": {state: (cF1, (low, high) or None)}, "bold": bool, "own": (label, value)}];
    own — the row's own reference (tick mark), references: common dashed lines {label: value}.
    """
    states = list(dict.fromkeys(s for r in rows for s in r["values"]))
    _check_series(dict.fromkeys(states))
    step = 0.28 if len(states) > 1 else 0
    with _figure(8.5, 1.5 + (0.5 if step else 0.42) * len(rows)) as (fig, ax):
        for y0, r in enumerate(rows):
            for i, state in enumerate(states):
                if state not in r["values"]:
                    continue
                value, ci = r["values"][state]
                y = y0 + step * (i - (len(states) - 1) / 2)
                if ci:
                    ax.plot([100 * ci[0], 100 * ci[1]], [y, y], color=COLORS[i], lw=2, solid_capstyle="butt", zorder=2)
                ax.plot(100 * value, y, marker=MARKERS[i], ms=8, color=COLORS[i], mec="white", mew=1.2, zorder=3)
                ax.annotate(f"{100 * value:.2f}", (1, y0), xycoords=("axes fraction", "data"), xytext=(8 + 42 * i, 0),
                            textcoords="offset points", va="center")
            if "own" in r:
                ax.plot(100 * r["own"], y0, marker="|", ms=17, mew=2, color=INK, zorder=4)
        for i, state in enumerate(states if len(states) > 1 else []):
            ax.annotate(state.replace(" ", "\n"), (1, 1), xycoords="axes fraction", xytext=(8 + 42 * i, 3), textcoords="offset points",
                        va="bottom", fontsize=8, color=MUTED)
        _rows_axis(ax, [r["label"] for r in rows], {i for i, r in enumerate(rows) if r.get("bold")})
        _vertical_references(ax, references or {})
        ax.set(xlabel="cF1, %")
        ax.set_title(title, pad=32 if len(states) > 1 else 20 if references else 10)
        own = [Line2D([], [], color=INK, marker="|", ls="", ms=13, mew=2, label="published by the authors (train+dev)")]
        _series_legend(fig, states, own if any("own" in r for r in rows) else None)
    return fig


def plot_steps(steps: list[str], series: dict[str, list[float]], references: dict[str, float] | None = None) -> Figure:
    """cF1 growth from step to step; points carry values, segments carry gains. references: horizontal lines."""
    _check_series(series)
    with _figure(8.5, 4.4) as (fig, ax):
        x = np.arange(len(steps))
        for i, (name, values) in enumerate(series.items()):
            y = 100 * np.array(values)
            ax.plot(x, y, color=COLORS[i], lw=2, marker=MARKERS[i], ms=9, mec="white", mew=1.2, label=name, zorder=3)
            for k in x:
                ax.annotate(f"{y[k]:.2f}", (k, y[k]), xytext=(0, 11), textcoords="offset points", ha="center", fontweight="bold",
                            bbox=BACKING | {"pad": 0.3})
            for k in x[1:]:
                ax.annotate(f"{y[k] - y[k - 1]:+.2f}", (k - 0.5, (y[k] + y[k - 1]) / 2), xytext=(0, -13), textcoords="offset points",
                            ha="center", va="center", color=MUTED, fontsize=9, bbox=BACKING)
        for name, value in (references or {}).items():
            ax.axhline(100 * value, color=INK, lw=1.2, ls=DASH, zorder=1)
            ax.annotate(f"{name}\n{100 * value:.2f}", (1, 100 * value), xycoords=("axes fraction", "data"), xytext=(5, 0),
                        textcoords="offset points", va="center", fontsize=9)
        ax.set_xticks(x, steps, color=INK)
        ax.set(ylabel="cF1 on test, %", xlim=(-0.45, len(steps) - 0.55), title="cF1 by assembly step")
        ax.margins(y=0.15)
        ax.grid(axis="y")
        if len(series) > 1:
            fig.legend(loc="outside lower center", ncols=len(series))
    return fig


def plot_precision_recall(groups: dict[str, dict[str, tuple[float, float]]], offsets: dict[str, tuple] | None = None) -> Figure:
    """cPrec and cRec of systems, grey lines are equal cF1. groups: {group: {system: (cPrec, cRec)}}.

    offsets — {system: (label offset x, y, alignment)} for labels that would otherwise overlap.
    """
    _check_series(groups)
    points = 100 * np.array([p for g in groups.values() for p in g.values()])
    (x0, y0), (x1, y1) = points.min(axis=0) - 1.5, points.max(axis=0) + (2.5, 1.5)
    with _figure(7, 5) as (fig, ax):
        x = np.linspace(x0, x1, 200)
        for f in range(int(min(x0, y0)), int(max(x1, y1)) + 1, 2):
            y = f * x / (2 * x - f)
            inside = (y >= y0) & (y <= y1) & (2 * x > f)
            if inside.sum() > 12:
                ax.plot(x[inside], y[inside], color=AXIS, lw=0.9, zorder=1)
                k = np.flatnonzero(inside)[-1]
                if x[k] > x0 + 0.15 * (x1 - x0):
                    ax.annotate(f"cF1 {f}", (x[k], y[k]), xytext=(-5, 7), textcoords="offset points", ha="right", color=MUTED, fontsize=8,
                                bbox=BACKING)
        for i, (name, systems) in enumerate(groups.items()):
            p = 100 * np.array(list(systems.values()))
            ax.scatter(p[:, 0], p[:, 1], s=75, color=COLORS[i], marker=MARKERS[i], edgecolors="white", linewidths=1.2, label=name, zorder=3)
            for label, xy in zip(systems, p):
                dx, dy, ha = (offsets or {}).get(label, (8, 0, "left"))
                ax.annotate(label, xy, xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=9, zorder=4)
        ax.set(xlim=(x0, x1), ylim=(y0, y1), xlabel="cPrec — precision, %", ylabel="cRec — recall, %", title="Precision and recall of the systems on test")
        fig.legend(loc="outside lower center", ncols=3)
    return fig


def plot_ranges(panels: dict[str, list[tuple[str, np.ndarray, str]]], xlabel: str, title: str) -> Figure:
    """Distributions by row: line 10-90%, bar 25-75%, marker and number are the mean.

    panels — {panel title: [(row, values, series)]}; all panels have the same rows, the series sets the colour.
    """
    first = next(iter(panels.values()))
    series = list(dict.fromkeys(s for *_, s in first))
    _check_series(dict.fromkeys(series))
    with _figure(8.5, 1.7 + 0.36 * len(first), len(panels), sharex=True, sharey=True, squeeze=False) as (fig, axes):
        for ax, (name, rows) in zip(axes[0], panels.items()):
            for y, (_, values, s) in enumerate(rows):
                color, marker = COLORS[series.index(s)], MARKERS[series.index(s)]
                q10, q25, q75, q90 = np.quantile(values, [0.1, 0.25, 0.75, 0.9])
                ax.plot([q10, q90], [y, y], color=color, lw=1.2, zorder=2)
                ax.plot([q25, q75], [y, y], color=color, lw=7, alpha=0.4, solid_capstyle="butt", zorder=2)
                ax.plot(values.mean(), y, marker=marker, ms=8, color=color, mec="white", mew=1.2, zorder=3)
                ax.annotate(f"{values.mean():.2f}", (1, y), xycoords=("axes fraction", "data"), xytext=(5, 0),
                            textcoords="offset points", va="center", fontsize=9)
            _rows_axis(ax, [r[0] for r in rows])
            ax.set(xlabel=xlabel)
            ax.set_title(name, fontsize=10, color=MUTED)
        fig.suptitle(title, x=0.01, ha="left", fontsize=11)
        _series_legend(fig, series)
    return fig


def plot_breakdown(panels: dict[str, dict[str, dict[str, float]]]) -> Figure:
    """Several measures side by side, each with its own axis. panels: {measure: {series: {model: fraction}}}."""
    series = list(dict.fromkeys(s for p in panels.values() for s in p))
    models = list(dict.fromkeys(m for p in panels.values() for d in p.values() for m in d))
    _check_series(dict.fromkeys(series))
    with _figure(9, 1.6 + 0.42 * len(models), len(panels), sharey=True, squeeze=False) as (fig, axes):
        for ax, (name, data) in zip(axes[0], panels.items()):
            for y, model in enumerate(models):
                values = [100 * data[s][model] for s in data if model in data[s]]
                if values:
                    ax.plot([min(values), max(values)], [y, y], color=AXIS, lw=2, zorder=1)
            for s, d in data.items():
                i = series.index(s)
                ax.scatter([100 * v for v in d.values()], [models.index(m) for m in d], s=75, color=COLORS[i], marker=MARKERS[i],
                           edgecolors="white", linewidths=1.2, zorder=3)
            _rows_axis(ax, models)
            ax.margins(x=0.15)
            ax.set(xlabel="%")
            ax.set_title(name, fontsize=10)
        _series_legend(fig, series)
    return fig


def plot_bars(series: dict[str, dict[str, float]], reference: tuple[str, dict[str, float]] | None = None, *, xlabel: str, title: str,
              fmt: str = "%.0f") -> Figure:
    """Fractions by row: {series: {row: fraction}}. reference: (label, {series: fraction}), a tick mark on every bar."""
    _check_series(series)
    rows = list(next(iter(series.values())))
    height = 0.7 / len(series)
    with _figure(8.5, 1.6 + 0.7 * len(rows)) as (fig, ax):
        for i, (name, values) in enumerate(series.items()):
            y = np.arange(len(rows)) + height * (i - (len(series) - 1) / 2)
            bars = ax.barh(y, [100 * values[r] for r in rows], height=height * 0.88, color=COLORS[i], label=name)
            ax.bar_label(bars, fmt=fmt, padding=5, color=INK)
            if reference:
                ax.vlines(np.full(len(y), 100 * reference[1][name]), y - height * 0.5, y + height * 0.5, color=INK, lw=2, zorder=4,
                          label=reference[0] if i == len(series) - 1 else None)
        _rows_axis(ax, rows)
        ax.margins(x=0.08)
        ax.set(xlabel=xlabel, title=title)
        fig.legend(loc="outside lower center", ncols=len(series) + 1)
    return fig


def plot_confusion(counts: dict[tuple[str, str], int], labels: list[str], title: str) -> Figure:
    """Confusion matrix: rows are gold, columns are predictions, numbers are tuples, colour is the share of the row."""
    m = np.array([[counts.get((g, p), 0) for p in labels] for g in labels], dtype=float)
    share = m / np.maximum(m.sum(axis=1, keepdims=True), 1)
    n = len(labels)
    with _figure(8.5, 1.8 + 0.42 * n) as (fig, ax):
        image = ax.imshow(np.ma.masked_equal(share, 0), cmap=HEAT, vmin=0, vmax=1, aspect="auto")
        for i in range(n):
            for j in range(n):
                if m[i, j]:
                    ax.text(j, i, f"{m[i, j]:.0f}", ha="center", va="center", color="white" if share[i, j] > 0.45 else INK, fontsize=9)
        ax.set_xticks(range(n), labels, rotation=40, ha="left", rotation_mode="anchor", color=INK, fontsize=8)
        ax.set_yticks(range(n), labels, color=INK, fontsize=8)
        ax.xaxis.tick_top()
        ax.tick_params(length=0)
        ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)
        ax.grid(which="minor", color=GRID, lw=0.8)
        ax.tick_params(which="minor", length=0)
        ax.spines[:].set_visible(False)
        ax.set(xlabel="predicted category", ylabel="category, gold")
        ax.xaxis.set_label_position("top")
        ax.set_title(title)
        bar = fig.colorbar(image, ax=ax, shrink=0.6, pad=0.02, label="share of row")
        bar.outline.set_visible(False)
    return fig


def plot_waterfall(start: tuple[str, float], changes: dict[str, float], end: str, title: str = "") -> Figure:
    """From one cF1 to another by components: points are the start and the end, bars are gains and losses."""
    value = 100 * start[1]
    points = [(start[0], value)]
    labels = [start[0], *changes, end]
    with _figure(8.5, 4) as (fig, ax):
        low = high = value
        for x, change in enumerate(changes.values(), start=1):
            new = value + 100 * change
            ax.bar(x, new - value, bottom=value, width=0.4, color=COLORS[0] if change > 0 else COLORS[1], zorder=2)
            ax.plot([x - 1, x + 0.2], [value, value], color=AXIS, lw=1, zorder=1)
            ax.annotate(f"{100 * change:+.2f}", (x, min(value, new)), xytext=(0, -5), textcoords="offset points", ha="center", va="top")
            value, low, high = new, min(low, new), max(high, value)
        points.append((end, value))
        ax.plot([len(labels) - 2, len(labels) - 1], [value, value], color=AXIS, lw=1, zorder=1)
        for x, (_, v) in zip((0, len(labels) - 1), points):
            ax.plot(x, v, marker="o", ms=10, color=INK, mec="white", zorder=3)
            ax.annotate(f"{v:.2f}", (x, v), xytext=(0, 10), textcoords="offset points", ha="center", fontweight="bold")
        pad = 0.18 * (high - low)
        ax.set(ylim=(low - pad, high + pad), ylabel="cF1 on test, %", title=title, xlim=(-0.5, len(labels) - 0.5))
        ax.set_xticks(range(len(labels)), labels, color=INK)
        ax.grid(axis="y")
    return fig


# ---------- Analysis of experiment 06 (analysis.ipynb) ----------
def plot_counts(rows: list[tuple[str, int, str]], *, xlabel: str, title: str) -> Figure:
    """Counts as bars. rows: [(label, number, note to the right of the number)]."""
    with _figure(8.5, 1.1 + 0.5 * len(rows)) as (fig, ax):
        ax.barh(range(len(rows)), [n for _, n, _ in rows], height=0.6, color=COLORS[0])
        for y, (_, n, note) in enumerate(rows):
            ax.annotate(str(n), (n, y), xytext=(6, 0), textcoords="offset points", va="center", fontweight="bold")
            ax.annotate(note, (n, y), xytext=(28, 0), textcoords="offset points", va="center", fontsize=9, color=MUTED)
        _rows_axis(ax, [label for label, *_ in rows])
        ax.set(xlabel=xlabel, title=title)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    return fig


def plot_vote_pairs(groups: dict[str, list[tuple[str, int, str, int]]], threshold: int, names: tuple[str, str], title: str) -> Figure:
    """Votes for two variants of one mention, the text of a variant is the label of its bar.

    groups — {group title: [(first variant, votes, second variant, votes)]}, names: names of the variants.
    """
    y, labels, ticks = 0.0, [], []
    with _figure(10.5, 1.5 + 0.35 * len(groups) + 0.66 * sum(map(len, groups.values()))) as (fig, ax):
        for header, rows in groups.items():
            ax.annotate(header, (0, y), xytext=(4, 0), textcoords="offset points", va="center", fontweight="bold")
            y += 0.95
            for row in rows:
                for i in (0, 1):
                    text, n = row[2 * i], row[2 * i + 1]
                    at = y + 0.5 * i
                    ax.barh(at, n, height=0.46, color=COLORS[i], zorder=2)
                    ax.annotate(str(n), (n, at), xytext=(5, 0), textcoords="offset points", va="center", fontsize=9, zorder=4, bbox=BACKING)
                    ticks.append(at)
                    labels.append(text)
                y += 1.3
            y += 0.2
        ax.axvline(threshold, color=INK, lw=1.2, ls=DASH, zorder=3)
        ax.annotate(f"threshold {threshold}", (threshold, 1), xycoords=("data", "axes fraction"), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9)
        ax.set_yticks(ticks, labels, color=INK, fontsize=9)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(y - 0.4, -0.6)
        ax.set_xlim(0, 1.06 * max(max(r[1], r[3]) for rows in groups.values() for r in rows))
        ax.grid(axis="x")
        ax.set_xlabel("votes")
        ax.set_title(title, pad=22)
        fig.legend(handles=[Line2D([], [], color=COLORS[i], marker="s", ls="", ms=9, label=n) for i, n in enumerate(names)],
                   loc="outside lower center", ncols=2)
    return fig


def plot_points(panels: dict[str, dict[str, dict[str, list[float]]]], *, xlabel: str, title: str) -> Figure:
    """Individual values as points, without averaging: {panel: {row: {series: [fractions]}}}. The line is zero."""
    first = next(iter(panels.values()))
    rows, names = list(first), list(next(iter(first.values())))
    _check_series(dict.fromkeys(names))
    with _figure(10, 1.5 + 0.55 * len(rows), len(panels), sharex=True, sharey=True, squeeze=False) as (fig, axes):
        for ax, (panel, values) in zip(axes[0], panels.items()):
            for y, row in enumerate(rows):
                for i, name in enumerate(names):
                    xs = [100 * x for x in values[row][name]]
                    ax.plot(xs, [y + 0.24 * (i - (len(names) - 1) / 2)] * len(xs), ls="", marker=MARKERS[i], ms=7, color=COLORS[i],
                            mec="white", mew=0.8, alpha=0.8, zorder=3)
            ax.axvline(0, color=INK, lw=1.2, zorder=1)
            _rows_axis(ax, rows)
            ax.set(xlabel=xlabel, title=panel)
        fig.suptitle(title, x=0.01, ha="left", fontsize=11)
        _series_legend(fig, names)
    return fig


def plot_differences(rows: list[dict], title: str) -> Figure:
    """cF1 differences with intervals and a zero line; rows with an interval above zero are filled. rows — [{"label", "diff", "ci", "bold"}]."""
    with _figure(8.5, 1.3 + 0.4 * len(rows)) as (fig, ax):
        ax.axvline(0, color=INK, lw=1.2, zorder=1)
        for y, r in enumerate(rows):
            diff, low, high = (100 * x for x in (r["diff"], *r["ci"]))
            color = COLORS[0] if low > 0 else MUTED
            ax.plot([low, high], [y, y], color=color, lw=2, solid_capstyle="butt", zorder=2)
            ax.plot(diff, y, marker="o", ms=8, mfc=color if low > 0 else "white", mec=color, mew=1.6, zorder=3)
            ax.annotate(f"{diff:+.2f} [{low:+.2f}; {high:+.2f}]", (1, y), xycoords=("axes fraction", "data"), xytext=(8, 0),
                        textcoords="offset points", va="center", fontsize=9)
        _rows_axis(ax, [r["label"] for r in rows], {i for i, r in enumerate(rows) if r.get("bold")})
        ax.set(xlabel="cF1 difference, points", title=title)
    return fig


def _calibration(ax, values, correct, edges, xlabel: str, title: str) -> None:
    """Share of correct items by bin (low; high], 95% Wilson interval; the dashed line is vote share = probability."""
    values, correct, edges = (np.asarray(x, dtype=float) for x in (values, correct, edges))
    if values.min() <= edges[0] or values.max() > edges[-1] + 1e-9:
        raise ValueError(f"Values {values.min():.3f}…{values.max():.3f} do not fit the bins {edges[0]}…{edges[-1]}")
    bins, z = np.searchsorted(edges, values - 1e-9) - 1, 1.96
    ax.plot([100 * edges[0], 100], [100 * edges[0], 100], color=INK, lw=1.2, ls=DASH, zorder=1)
    for b in np.unique(bins):
        x, n, p = values[bins == b].mean(), (bins == b).sum(), correct[bins == b].mean()
        mid, half = (p + z * z / (2 * n)) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        ax.plot([100 * x] * 2, [100 * (mid - half), 100 * (mid + half)], color=COLORS[0], lw=2, solid_capstyle="butt", zorder=2)
        ax.plot(100 * x, 100 * p, marker="o", ms=8, color=COLORS[0], mec="white", mew=1.2, zorder=3)
    ax.set(xlabel=xlabel, ylabel="of them correct, %", ylim=(-3, 103))
    ax.set_title(title, fontsize=10)
    ax.grid(axis="y")


def plot_votes_calibration(values, correct, edges, threshold: float) -> Figure:
    """Left: how many correct and spurious pairs received a given share of votes, right: which part of them is correct.

    values — vote share of each pair, correct: whether it is correct, edges: bin edges. A first bar that is too high is cut and labelled.
    """
    values, correct, edges = np.asarray(values, dtype=float), np.asarray(correct, dtype=bool), np.asarray(edges, dtype=float)
    with _figure(9.5, 4.2, 2, gridspec_kw={"width_ratios": (1.25, 1)}) as (fig, (left, right)):
        _calibration(right, values, correct, edges, "share of votes for the pair, %", "Vote share and share of correct pairs")
        bins = np.searchsorted(edges, values - 1e-9) - 1
        good, bad = (np.bincount(bins[m], minlength=len(edges) - 1) for m in (correct, ~correct))
        x, width = 50 * (edges[:-1] + edges[1:]), 92 * np.diff(edges)
        left.bar(x, good, width, color=COLORS[0], label="correct (in gold)")
        left.bar(x, bad, width, bottom=good, color=AXIS, label="spurious")
        top = 1.4 * np.sort(good + bad)[-2]
        left.set_ylim(0, top)
        for k in np.flatnonzero(good + bad > top):
            left.annotate(f"↑ total {good[k] + bad[k]}", (x[k], top), xytext=(10, -4), textcoords="offset points", va="top", fontsize=9)
        left.axvline(100 * threshold, color=INK, lw=1.2, ls=DASH)
        left.annotate("threshold", (100 * threshold, 0.8), xycoords=("data", "axes fraction"), xytext=(5, 0), textcoords="offset points", fontsize=9)
        left.set(xlabel="share of votes for the pair, %", ylabel="number of pairs")
        left.set_title("Proposed pairs", fontsize=10)
        left.grid(axis="y")
        left.legend(loc="upper right", fontsize=9)
    return fig


def plot_category(shares: dict[str, dict[str, float]], values, correct, edges) -> Figure:
    """Left: category accuracy by group of pairs {series: {group: fraction}}, right: accuracy by the share of votes for the category."""
    _check_series(shares)
    rows = list(dict.fromkeys(g for s in shares.values() for g in s))
    with _figure(9.5, 3.6, 2) as (fig, (left, right)):
        height = 0.7 / len(shares)
        for i, (name, s) in enumerate(shares.items()):
            present = [g for g in rows if g in s]
            y = [rows.index(g) + (height * (i - (len(shares) - 1) / 2) if sum(g in x for x in shares.values()) > 1 else 0) for g in present]
            bars = left.barh(y, [100 * s[g] for g in present], height * 0.88, color=COLORS[i], label=name)
            left.bar_label(bars, fmt="%.1f", padding=4, color=INK)
        _rows_axis(left, rows)
        left.set(xlabel="category correct, %", xlim=(0, 112), xticks=range(0, 101, 25))
        left.set_title("Category accuracy of matched pairs", fontsize=10)
        fig.legend(*left.get_legend_handles_labels(), loc="outside lower center", ncols=len(shares))
        _calibration(right, values, correct, edges, "share of ST3 votes for the chosen category, %", "Vote share and category accuracy")
    return fig
