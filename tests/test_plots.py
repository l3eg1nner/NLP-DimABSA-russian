import io

import numpy as np
import pytest

pytest.importorskip("matplotlib")

import plots  # noqa: E402


def render(fig) -> None:
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    assert buf.getvalue().startswith(b"\x89PNG")


def history(n):
    return [{"step": i, "loss": float(i), "grad_norm": 1.0, "lr": 1e-4} for i in range(1, n + 1)]


def line(fig, label):
    return next(x for x in fig.axes[0].lines if x.get_label() == label)


def test_plot_loss_epoch_means_and_dev():
    fig = plots.plot_loss(history(10), 4)  # последняя эпоха неполная
    means = [x.get_ydata()[0] for x in fig.axes[0].lines if x.get_color() == "#0f4a96"]
    assert means == [2.5, 6.5, 9.5]
    assert "dev" not in [x.get_label() for x in fig.axes[0].lines]
    render(fig)

    fig = plots.plot_loss(history(8), 4, [{"step": 4, "loss": 3.0}, {"step": 8, "loss": 20.0}])
    assert list(line(fig, "dev").get_ydata()) == [3.0, 20.0]
    assert fig.axes[0].get_ylim()[1] > 20
    render(fig)


def test_plot_loss_one_step_and_empty():
    render(plots.plot_loss(history(1), 81))
    with pytest.raises(ValueError):
        plots.plot_loss([], 81)


def test_votes_sorted_numerically_in_percent():
    curve = {k: {"mean": int(k) / 100, "sd": 0.0 if k == "15" else 0.01} for k in ("10", "15", "5", "1")}
    fig = plots.plot_votes({"а": curve})
    assert list(line(fig, "а").get_ydata()) == pytest.approx([1, 5, 10, 15])
    render(fig)


def test_intervals_and_gains():
    rows = [{"label": "а", "value": 0.5, "ci": (0.4, 0.6)}, {"label": "б", "value": 0.55, "ci": (0.5, 0.6), "diagnostic": True}]
    render(plots.plot_intervals(rows, ("лидер", 0.58), "диагностика"))
    with pytest.raises(ValueError):
        plots.plot_intervals(rows[::-1])
    fig = plots.plot_error_gains({"а": {"x": 0.01, "y": 0.02}, "б": {"x": 0.03, "y": 0.01}})
    assert [t.get_text() for t in fig.axes[0].get_yticklabels()] == ["y", "x"]
    render(fig)


def test_analysis_plots_render():
    render(plots.plot_epoch_losses({m: {"train": [0.4, 0.2], "dev": [0.3, 0.5]} for m in ("а", "б")}))
    render(plots.plot_systems([{"label": "а", "values": {"до": (0.5, (0.4, 0.6)), "после": (0.6, None)}, "bold": True, "own": 0.55}], {"x": 0.5, "y": 0.6}))
    render(plots.plot_precision_recall({"а": {"x": (0.5, 0.6), "y": (0.6, 0.5)}}))
    render(plots.plot_ranges({"п": [("x", np.arange(9.0), "gold"), ("y", np.arange(9.0), "pred")]}, "a", "t"))
    render(plots.plot_breakdown({"п": {"ST2": {"x": 0.5}, "ST3": {"x": 0.6, "y": 0.4}}, "к": {"ST3": {"x": 0.9}}}))
    render(plots.plot_bars({"а": {"x": 0.1, "y": 0.2}, "б": {"x": 0.3, "y": 0.1}}, ("граница", {"а": 0.2, "б": 0.25}), xlabel="x", title="t"))
    render(plots.plot_confusion({("A", "A"): 5, ("A", "B"): 1}, ["A", "B"], "t"))


def test_steps_and_waterfall_end_values():
    texts = lambda fig: [t.get_text() for t in fig.axes[0].texts]
    fig = plots.plot_steps(["1", "2"], {"а": [0.5, 0.52]}, {"x": 0.51})
    assert {"50.00", "52.00", "+2.00"} <= set(texts(fig))
    render(fig)
    fig = plots.plot_waterfall(("а", 0.6), {"x": -0.05, "y": 0.01}, "б")
    assert {"60.00", "-5.00", "+1.00", "56.00"} <= set(texts(fig))
    render(fig)
