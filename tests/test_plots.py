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
    assert "symlog" in fig.axes[1].get_xlabel()


def test_hist_plain_with_marks(firms):
    fig = plots.hist_plain(firms["age"], "Возраст", "лет", marks={33: "1991 год"})
    labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert "1991 год" in labels


def test_corr_heatmap_uses_russian_labels(firms):
    fig = plots.corr_heatmap(firms[["age", "B_assets"]].corr(), "corr")
    ticks = [t.get_text() for t in fig.axes[0].get_xticklabels()]
    assert "Итог баланса" in ticks


def test_pearson_vs_spearman(firms):
    pairs = an.corr_pairs(firms[["B_assets", "PL_revenue", "age"]])
    fig = plots.pearson_vs_spearman(pairs, "p vs s")
    assert len(fig.axes[0].get_yticklabels()) == 3


def test_scatter_grid_one_and_many(firms):
    fig = plots.scatter_grid(firms, [("B_assets", "B_total_equity")], highlight=3)
    assert fig.axes[0].get_xscale() == "symlog"
    fig = plots.scatter_grid(firms, [("B_assets", "B_total_equity"), ("PL_revenue", "B_assets")])
    assert len(fig.axes) == 2


def test_giant_effect(firms):
    fig = plots.giant_effect(firms, "B_assets", "B_total_equity", giant=3)
    assert "Pearson" in fig.axes[0].get_title()


def test_flags_bar_and_geo(firms, tmp_path):
    fig = plots.flags_bar(an.red_flags(firms), "flags")
    plots.save(fig, tmp_path / "sub" / "f.png")
    assert (tmp_path / "sub" / "f.png").exists()
    assert isinstance(plots.geo_scatter(firms, "geo"), Figure)
