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
    fig = plots.plot_loss(history(10), 4)  # the last epoch is incomplete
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
    fig = plots.plot_votes({"a": curve})
    assert list(line(fig, "a").get_ydata()) == pytest.approx([1, 5, 10, 15])
    render(fig)


def test_intervals_and_gains():
    rows = [{"label": "a", "value": 0.5, "ci": (0.4, 0.6)}, {"label": "b", "value": 0.55, "ci": (0.5, 0.6), "diagnostic": True}]
    render(plots.plot_intervals(rows, ("leader", 0.58), "diagnostic"))
    with pytest.raises(ValueError):
        plots.plot_intervals(rows[::-1])
    fig = plots.plot_error_gains({"a": {"x": 0.01, "y": 0.02}, "b": {"x": 0.03, "y": 0.01}})
    assert [t.get_text() for t in fig.axes[0].get_yticklabels()] == ["y", "x"]
    render(fig)


def test_analysis_plots_render():
    render(plots.plot_epoch_losses({m: {"train": [0.4, 0.2], "dev": [0.3, 0.5]} for m in ("a", "b")}))
    render(plots.plot_systems([{"label": "a", "values": {"before": (0.5, (0.4, 0.6)), "after": (0.6, None)}, "bold": True, "own": 0.55}], {"x": 0.5, "y": 0.6}))
    render(plots.plot_precision_recall({"a": {"x": (0.5, 0.6), "y": (0.6, 0.5)}}))
    render(plots.plot_ranges({"p": [("x", np.arange(9.0), "gold"), ("y", np.arange(9.0), "pred")]}, "a", "t"))
    render(plots.plot_breakdown({"p": {"ST2": {"x": 0.5}, "ST3": {"x": 0.6, "y": 0.4}}, "k": {"ST3": {"x": 0.9}}}))
    render(plots.plot_bars({"a": {"x": 0.1, "y": 0.2}, "b": {"x": 0.3, "y": 0.1}}, ("limit", {"a": 0.2, "b": 0.25}), xlabel="x", title="t"))
    render(plots.plot_confusion({("A", "A"): 5, ("A", "B"): 1}, ["A", "B"], "t"))


def test_steps_and_waterfall_end_values():
    texts = lambda fig: [t.get_text() for t in fig.axes[0].texts]
    fig = plots.plot_steps(["1", "2"], {"a": [0.5, 0.52]}, {"x": 0.51})
    assert {"50.00", "52.00", "+2.00"} <= set(texts(fig))
    render(fig)
    fig = plots.plot_waterfall(("a", 0.6), {"x": -0.05, "y": 0.01}, "b")
    assert {"60.00", "-5.00", "+1.00", "56.00"} <= set(texts(fig))
    render(fig)


def test_plot_differences_fills_only_intervals_above_zero():
    fig = plots.plot_differences([{"label": "a", "diff": 0.01, "ci": (0.002, 0.02), "bold": True}, {"label": "b", "diff": 0.01, "ci": (-0.002, 0.02)}], "t")
    dots = [x for x in fig.axes[0].lines if x.get_marker() == "o"]
    assert [x.get_markerfacecolor() for x in dots] == [plots.COLORS[0], "white"]
    render(fig)


def test_plot_votes_calibration_bins_include_the_upper_edge():
    values, correct = [0.1] * 50 + [0.5, 0.5, 0.6, 1.0], [False] * 50 + [True, False, True, True]
    fig = plots.plot_votes_calibration(values, correct, [0, 0.5, 1], 61 / 120)
    good, bad = fig.axes[0].containers
    assert [b.get_height() for b in good] == [1, 2] and [b.get_height() for b in bad] == [51, 0]
    points = [(x.get_xdata()[0], x.get_ydata()[0]) for x in fig.axes[1].lines if x.get_marker() == "o"]
    assert points[0] == pytest.approx((100 * 6 / 52, 100 / 52)) and points[1] == pytest.approx((80, 100))
    assert any("total 52" in t.get_text() for t in fig.axes[0].texts)
    render(fig)
    with pytest.raises(ValueError):
        plots.plot_votes_calibration([0.4], [True], [0.5, 1], 0.5)


def test_plot_category():
    shares = {"05": {"shared": 0.9, "dropped": 0.8}, "06": {"shared": 0.9, "new": 0.7}}
    fig = plots.plot_category(shares, [0.5, 1.0, 1.0], [False, True, True], [0.4, 0.6, 1.0])
    assert [t.get_text() for t in fig.axes[0].get_yticklabels()] == ["shared", "dropped", "new"]
    render(fig)


def test_plot_counts_vote_pairs_points():
    fig = plots.plot_counts([("a", 4, "note"), ("b", 13, "")], xlabel="pairs", title="t")
    assert [b.get_width() for b in fig.axes[0].patches] == [4, 13]
    render(fig)

    fig = plots.plot_vote_pairs({"g1": [("long", 0, "short", 120)], "g2": [("d", 51, "k", 69)]}, 61, ("correct", "chosen"), "t")
    assert [b.get_width() for b in fig.axes[0].patches] == [0, 120, 51, 69]
    assert [t.get_text() for t in fig.axes[0].get_yticklabels()] == ["long", "short", "d", "k"]
    render(fig)

    fig = plots.plot_points({"ST2": {"A": {"all": [0.01], "pairs": [-0.02, 0.03]}}, "ST3": {"A": {"all": [0.0], "pairs": [0.01]}}}, xlabel="x", title="t")
    assert [list(x.get_xdata()) for x in fig.axes[0].lines[:2]] == [[1], [-2, 3]]
    render(fig)
