import io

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
