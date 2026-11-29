import numpy as np
import pandas as pd

MONEY = ("B_", "PL_")
ASSET_COLS = [
    "B_noncurrent_assets", "B_fixed_assets", "B_current_assets", "B_inventories",
    "B_accounts_receivable", "B_cash_equivalents", "B_assets",
]

# подписи для графиков, чтобы не читать B_shortterm_payables
RU = {
    "age": "Возраст, лет",
    "simplified": "Упрощённая форма",
    "lat": "Широта",
    "lon": "Долгота",
    "B_noncurrent_assets": "Внеоборотные активы",
    "B_fixed_assets": "Основные средства",
    "B_current_assets": "Оборотные активы",
    "B_inventories": "Запасы",
    "B_accounts_receivable": "Дебиторка",
    "B_cash_equivalents": "Денежные средства",
    "B_total_equity": "Капитал",
    "B_longterm_liab": "Долгосрочные обяз.",
    "B_shortterm_liab": "Краткосрочные обяз.",
    "B_shortterm_payables": "Кредиторка",
    "B_assets": "Итог баланса",
    "PL_revenue": "Выручка",
    "PL_cost_of_sales": "Себестоимость",
    "PL_profit_from_sales": "Прибыль от продаж",
    "PL_net_profit": "Чистая прибыль",
    "PL_income_tax": "Налог на прибыль",
}


def money_cols(df):
    return [c for c in df.columns if c.startswith(MONEY)]


def fill_money(df):
    # пустая строка в отчёте = компания её не заполняла, по сути это ноль
    out = df.copy()
    cols = money_cols(out)
    out[cols] = out[cols].fillna(0)
    return out


def quality_report(df):
    return pd.DataFrame({
        "пропуски, %": df.isna().mean() * 100,
        "нули, %": (df == 0).mean() * 100,
        "отрицательные, %": (df < 0).mean() * 100,
    }).round(1)


def mean_vs_median(df, cols=None):
    cols = cols or money_cols(df)
    t = pd.DataFrame({"среднее": df[cols].mean(), "медиана": df[cols].median()})
    t["среднее / медиана"] = (t["среднее"] / t["медиана"].replace(0, np.nan)).round(1)
    return t


def iqr_bounds(s, k=1.5):
    q1, q3 = s.quantile([0.25, 0.75])
    return q1 - k * (q3 - q1), q3 + k * (q3 - q1)


def iqr_outliers(s, k=1.5, log=False):
    v = s.dropna()
    if log:
        # в лог-шкале смотрим только положительные, log10 от нуля не возьмёшь
        v = np.log10(v[v > 0])
    lo, hi = iqr_bounds(v, k)
    return v[(v < lo) | (v > hi)].index


def corr_pairs(df):
    p = df.corr()
    s = df.corr(method="spearman")
    cols = list(p.columns)
    # каждая пара один раз, без диагонали
    rows = [(a, b, p.loc[a, b], s.loc[a, b]) for i, a in enumerate(cols) for b in cols[i + 1:]]
    out = pd.DataFrame(rows, columns=["колонка 1", "колонка 2", "pearson", "spearman"])
    out["разница"] = out["pearson"] - out["spearman"]
    return out


def top_by(pairs, col, n=10):
    return pairs.reindex(pairs[col].abs().sort_values(ascending=False).index).head(n)


def balance_check(df, tol=4):
    # актив: 1600 = 1100 + 1200, пассив: 1600 = 1300 + 1400 + 1500
    # tol=4 тыс. руб. — тот же порог, что у авторов RFSD
    x = fill_money(df)
    out = pd.DataFrame(index=x.index)
    out["разрыв актива"] = x["B_assets"] - x["B_noncurrent_assets"] - x["B_current_assets"]
    out["разрыв пассива"] = (
        x["B_assets"] - x["B_total_equity"] - x["B_longterm_liab"] - x["B_shortterm_liab"]
    )
    out["актив сходится"] = out["разрыв актива"].abs() <= tol
    out["пассив сходится"] = out["разрыв пассива"].abs() <= tol
    return out


def red_flags(df):
    x = fill_money(df)
    return pd.Series({
        "нет выручки": (x["PL_revenue"] == 0).mean(),
        "убыток": (x["PL_net_profit"] < 0).mean(),
        "отрицательный капитал": (x["B_total_equity"] < 0).mean(),
        "прибыль больше выручки": (
            (x["PL_net_profit"] > x["PL_revenue"]) & (x["PL_net_profit"] > 0)
        ).mean(),
        "отрицательные строки актива": (x[ASSET_COLS] < 0).any(axis=1).mean(),
        "пассив не сходится": (~balance_check(df)["пассив сходится"]).mean(),
    }).sort_values(ascending=False)


def top_share(s, n=5):
    return s.nlargest(n).sum() / s.sum()


def without_top(df, col, n=1):
    return df.drop(index=df[col].nlargest(n).index)
