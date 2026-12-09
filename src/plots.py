"""Графики для отчётов по экспериментам: только matplotlib и numpy.

Каждая функция возвращает закрытую в pyplot фигуру, поэтому в ноутбуке она показывается один раз,
если стоит последней строкой ячейки. Доли (cF1 и т.п.) передаются от 0 до 1, на графике проценты.
Ряды различаются не только цветом, но и формой метки или порядком.
"""
from __future__ import annotations

from contextlib import contextmanager

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLORS, MARKERS = ("#257de0", "#f47230", "#00b894"), ("o", "s", "^")  # проверены на различимость, порядок не менять
BACKING = {"facecolor": "white", "edgecolor": "none", "pad": 1.5}  # подложка, чтобы линии не шли сквозь текст
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "figure.dpi": 120,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": AXIS, "axes.labelcolor": MUTED, "axes.titlesize": 11, "axes.titlelocation": "left", "axes.titlepad": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": MUTED, "ytick.labelcolor": MUTED, "legend.frameon": False,
}


@contextmanager
def _figure(width: float, height: float):
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(width, height), layout="constrained")
        try:
            yield fig, ax
        finally:
            plt.close(fig)


def _check_series(series: dict) -> None:
    if not 1 <= len(series) <= len(COLORS):
        raise ValueError(f"Рядов должно быть от 1 до {len(COLORS)}, передано {len(series)}")


def plot_loss(history: list[dict], steps_per_epoch: float, val_history: list[dict] | None = None) -> Figure:
    """Потери на обучении по шагам, среднее за эпоху, границы эпох и, если переданы, потери на dev.

    history — [{"step", "loss", "grad_norm", "lr"}], val_history — [{"step", "loss"}]. Шаги считаются с 1.
    """
    if not history or steps_per_epoch <= 0:
        raise ValueError("Нужны непустая history и steps_per_epoch > 0")
    step, loss = (np.array([h[k] for h in history], dtype=float) for k in ("step", "loss"))
    epoch = np.ceil(step / steps_per_epoch - 1e-9).astype(int)  # шаг на границе относится к закончившейся эпохе
    with _figure(8.5, 4.2) as (fig, ax):
        ax.plot(step, loss, color="#84b9f3", lw=1, label="обучение, каждый шаг")
        for i, e in enumerate(np.unique(epoch)):
            x, mean = step[epoch == e], loss[epoch == e].mean()
            ax.plot([x[0] - 1, x[-1]], [mean, mean], color="#0f4a96", lw=2.5, solid_capstyle="butt",
                    label="обучение, среднее за эпоху" if i == 0 else None)
            ax.annotate(f"эпоха {e}\nсреднее {mean:.3f}", ((x[0] - 1 + x[-1]) / 2, 1), xycoords=("data", "axes fraction"), xytext=(0, -4),
                        textcoords="offset points", ha="center", va="top", color=MUTED, bbox=BACKING)
            if i:
                ax.axvline(x[0] - 1, color=AXIS, lw=0.8, zorder=0)
        if val_history:
            ax.plot([v["step"] for v in val_history], [v["loss"] for v in val_history], color=COLORS[1], lw=2, marker="s",
                    ms=7, mec="white", mew=1.2, label="dev", zorder=4)
        top = max([loss.max()] + [v["loss"] for v in val_history or []])
        ax.set(xlim=(step[0] - 1, step[-1] * 1.01), ylim=(0, top * 1.25), xlabel="шаг обучения", ylabel="потери",
               title="Потери на обучении" + (" и dev" if val_history else ""))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="y")
        fig.legend(loc="outside lower center", ncols=3)
    return fig


def plot_votes(curves: dict[str, dict]) -> Figure:
    """cF1 от числа голосующих ответов. curves — {ряд: {число ответов: {"mean", "sd"}}}, sd = 0 не рисуется."""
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
        ax.set(xticks=counts, xlabel="число ответов в голосовании", ylabel="cF1, %", title="cF1 от числа ответов, среднее ± SD")
        ax.margins(x=0.12)
        ax.grid(axis="y")
        ax.legend(loc="lower right")
    return fig


def plot_intervals(rows: list[dict], reference: tuple[str, float] | None = None, diagnostic_note: str = "") -> Figure:
    """cF1 систем с интервалами, сверху вниз в порядке rows.

    rows — [{"label", "value", "ci": (низ, верх), "diagnostic": bool}]; диагностика рисуется серым с пустой меткой
    и отделяется чертой с подписью diagnostic_note, такие строки должны идти последними. reference — (подпись, значение).
    """
    flags = [bool(r.get("diagnostic")) for r in rows]
    n_main = flags.count(False)
    if not rows or flags != sorted(flags) or n_main > len(COLORS):
        raise ValueError(f"Нужны строки, диагностика в конце, остальных не больше {len(COLORS)}")
    gap = 0.6 if 0 < n_main < len(rows) else 0  # место под подпись группы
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
            ax.axvline(100 * value, color=INK, lw=1.3, ls=(0, (4, 3)), zorder=1)
            ax.annotate(f"{name} {100 * value:.2f}", (100 * value, 1), xycoords=("data", "axes fraction"), xytext=(5, -2),
                        textcoords="offset points", va="top")
        ax.set(ylim=(ys[-1] + 0.5, -0.8), xlabel="cF1, %", title="cF1 и 95% интервал")
        ax.set_yticks(ys, [r["label"] for r in rows], color=INK)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x")
    return fig


def plot_error_gains(series: dict[str, dict[str, float]]) -> Figure:
    """Прирост cF1, если исправить только один вид ошибок: {ряд: {вид: прирост}}. Порядок видов — по первому ряду."""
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
        ax.set(xlabel="прирост cF1, пункты", title="Прирост cF1, если исправить только этот вид ошибок")
        ax.margins(x=0.08)
        ax.grid(axis="x")
        if len(names) > 1:
            ax.legend(loc="lower right", title="в каждой паре сверху вниз", alignment="left")
    return fig
