import matplotlib.pyplot as plt
import pandas as pd
import pytest
from matplotlib.figure import Figure

from rfsd_eda import analysis as an
from rfsd_eda import plots


@pytest.fixture(autouse=True)
def _close():
    plots.setup()
    yield
    plt.close("all")


def test_symlog_keeps_sign():
    out = plots.symlog(pd.Series([-99, 0, 99]))
    assert out.tolist() == [-2.0, 0.0, 2.0]


def test_hist_money_both_modes(firms):
    assert isinstance(plots.hist_money(firms["B_assets"], "Итог"), Figure)
    fig = plots.hist_money(firms["PL_net_profit"], "Прибыль", signed=True)
    assert "symlog" in fig.axes[1].get_xlabel() and "symlog" in fig.axes[1].get_title()
    fig = plots.hist_money(pd.Series([1000.0, 3751.0, 5000.0]), "Выручка")
    labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert "медиана = 3 751" in labels


def test_num_uses_russian_separator():
    assert plots.num(1234567.4) == "1 234 567"


def test_hist_plain_with_marks(firms):
    fig = plots.hist_plain(firms["age"], "Возраст", "лет", marks={33: "1991 год"})
    labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert "1991 год" in labels
    assert fig.axes[0].get_xlim()[0] == firms["age"].min() - 1


def test_hist_plain_integer_bins(firms):
    fig = plots.hist_plain(firms["age"], "Возраст", "лет", integer=True)
    ax = fig.axes[0]
    # ось не уходит ниже min - 1 и каждый столбик ровно один год
    assert ax.get_xlim()[0] == firms["age"].min() - 0.5
    widths = {round(p.get_width(), 6) for p in ax.patches}
    assert widths == {1.0}
    assert len(ax.patches) == int(firms["age"].max() - firms["age"].min()) + 1


def test_corr_heatmap_uses_russian_labels(firms):
    fig = plots.corr_heatmap(firms[["age", "B_assets"]].corr(), "corr")
    ticks = [t.get_text() for t in fig.axes[0].get_xticklabels()]
    assert "Итог баланса" in ticks
    assert fig.axes[0].get_xlabel() == fig.axes[0].get_ylabel() == "колонка"


def test_pearson_vs_spearman(firms):
    pairs = an.corr_pairs(firms[["B_assets", "PL_revenue", "age"]])
    fig = plots.pearson_vs_spearman(pairs, "p vs s")
    assert len(fig.axes[0].get_yticklabels()) == 3
    assert fig.axes[0].get_ylabel() == "пара колонок"


def _legend(ax):
    return [t.get_text() for t in ax.get_legend().get_texts()]


def test_scatter_grid_one_and_many(firms):
    fig = plots.scatter_grid(firms, [("B_assets", "B_total_equity")], highlight=3)
    assert fig.axes[0].get_xscale() == "symlog"
    assert "самая крупная компания" in _legend(fig.axes[0])
    fig = plots.scatter_grid(firms, [("B_assets", "B_total_equity"), ("PL_revenue", "B_assets")])
    assert len(fig.axes) == 2


def test_scatter_grid_highlight_only_on_chosen_pair(firms):
    pairs = [("PL_revenue", "B_assets"), ("B_assets", "B_total_equity")]
    fig = plots.scatter_grid(firms, pairs, highlight=3, highlight_on=[("B_assets", "B_total_equity")])
    assert "самая крупная компания" not in _legend(fig.axes[0])
    assert "самая крупная компания" in _legend(fig.axes[1])


def test_giant_effect(firms):
    fig = plots.giant_effect(firms, "B_assets", "B_total_equity", giant=3)
    assert "Pearson" in fig.axes[0].get_title()


def test_flags_bar_and_geo(firms, tmp_path):
    fig = plots.flags_bar(an.red_flags(firms), "flags")
    assert fig.axes[0].get_ylabel() == "что проверяли"
    assert "50,0 %" in [t.get_text() for t in fig.axes[0].texts]
    plots.save(fig, tmp_path / "sub" / "f.png")
    assert (tmp_path / "sub" / "f.png").exists()
    assert isinstance(plots.geo_scatter(firms, "geo"), Figure)
