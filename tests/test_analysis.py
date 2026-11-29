import numpy as np
import pandas as pd

from rfsd_eda import analysis as an


def test_money_cols_and_fill(firms):
    cols = an.money_cols(firms)
    assert "age" not in cols and "PL_revenue" in cols
    filled = an.fill_money(firms)
    assert filled[cols].isna().sum().sum() == 0
    assert filled["lat"].isna().sum() == 1  # координаты не трогаем


def test_quality_report(firms):
    q = an.quality_report(firms)
    assert q.loc["lat", "пропуски, %"] == 25.0
    assert q.loc["B_total_equity", "отрицательные, %"] == 25.0
    assert q.loc["B_longterm_liab", "нули, %"] == 75.0


def test_mean_vs_median(firms):
    t = an.mean_vs_median(firms, ["B_assets"])
    assert t.loc["B_assets", "медиана"] == 100
    assert t.loc["B_assets", "среднее / медиана"] == 3.0
    assert np.isnan(an.mean_vs_median(firms, ["B_longterm_liab"]).iloc[0, 2])
    assert len(an.mean_vs_median(firms)) == len(an.money_cols(firms))


def test_iqr_outliers_plain_and_log():
    s = pd.Series([1, 2, 3, 4, 5, 1000, np.nan])
    assert list(an.iqr_outliers(s)) == [5]
    s2 = pd.Series([10, 100, 1000, 10_000, 100_000, 10**12, 0, -5])
    assert list(an.iqr_outliers(s2, log=True)) == [5]


def test_corr_pairs_and_top():
    df = pd.DataFrame({"a": [1, 2, 3, 4, 100], "b": [2, 4, 6, 8, 10], "c": [5, 3, 4, 1, 2]})
    pairs = an.corr_pairs(df)
    assert len(pairs) == 3
    ab = pairs[(pairs["колонка 1"] == "a") & (pairs["колонка 2"] == "b")].iloc[0]
    assert ab["spearman"] == 1.0 and ab["pearson"] < 1.0
    assert ab["разница"] == ab["pearson"] - ab["spearman"]
    top = an.top_by(pairs, "spearman", n=1)
    assert top.iloc[0]["колонка 2"] == "b"


def test_balance_check(firms):
    b = an.balance_check(firms)
    assert b["актив сходится"].tolist() == [True, True, True, True]
    # у первой компании капитал -20 + 120 = 100 сходится, у третьей капитала нет
    assert b["пассив сходится"].tolist() == [True, True, False, True]
    assert b.loc[2, "разрыв пассива"] == 9


def test_red_flags(firms):
    f = an.red_flags(firms)
    assert f["нет выручки"] == 0.5
    assert f["убыток"] == 0.25
    assert f["отрицательный капитал"] == 0.25
    assert f["прибыль больше выручки"] == 0.25
    assert f["отрицательные строки актива"] == 0.25
    assert f["пассив не сходится"] == 0.25
    assert f.is_monotonic_decreasing


def test_top_share_and_without_top(firms):
    assert an.top_share(firms["B_assets"], 1) == 1000 / 1210
    assert len(an.without_top(firms, "B_assets")) == 3
    assert 3 not in an.without_top(firms, "B_assets").index
