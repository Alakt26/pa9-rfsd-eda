from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from .analysis import RU, iqr_bounds

BLUE, GREEN, RED, ORANGE = "#4C72B0", "#55A868", "#C44E52", "#DD8452"


def setup():
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 110


def save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=130)


def num(v):
    # 3 751 вместо 3,751
    return f"{v:,.0f}".replace(",", " ")


def symlog(v):
    # знак сохраняем, модуль сжимаем — так влезают и убытки, и прибыль
    return np.sign(v) * np.log10(1 + np.abs(v))


def hist_money(s, title, unit="тыс. руб.", signed=False, bins=40):
    v = s.dropna()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.3))

    a1.hist(v, bins=bins, color=BLUE, label=f"компаний: {len(v)}")
    a1.axvline(v.median(), color=RED, ls="--", label=f"медиана = {num(v.median())}")
    a1.axvline(v.mean(), color=ORANGE, ls="--", label=f"среднее = {num(v.mean())}")
    a1.set(title=f"{title}: как есть", xlabel=unit, ylabel="число компаний")
    a1.legend()

    if signed:
        a2.hist(symlog(v), bins=bins, color=GREEN, label="sign(x)·log10(1+|x|)")
        a2.axvline(0, color="black", lw=1, label="ноль")
        a2.set(title=f"{title}: symlog-шкала", xlabel=f"{unit}, symlog-шкала")
    else:
        pos = np.log10(v[v > 0])
        lo, hi = iqr_bounds(pos)
        a2.hist(pos, bins=bins, color=GREEN, label=f"только > 0: {len(pos)}")
        a2.axvline(lo, color=RED, ls=":", label="границы IQR в лог-шкале")
        a2.axvline(hi, color=RED, ls=":")
        a2.set(title=f"{title}: лог-шкала", xlabel=f"log10({unit})")
    a2.set(ylabel="число компаний")
    a2.legend()
    fig.tight_layout()
    return fig


def hist_plain(s, title, xlabel, bins=40, marks=None, integer=False):
    v = s.dropna()
    _, hi = iqr_bounds(v)
    left = v.min() - 1
    if integer:
        # целые значения: по столбику на каждое, иначе соседние годы слипаются
        bins = np.arange(v.min() - 0.5, v.max() + 1.5)
        left = v.min() - 0.5
    fig, ax = plt.subplots(figsize=(10, 4.3))
    ax.hist(v, bins=bins, color=BLUE, label=f"компаний: {len(v)}")
    ax.axvline(hi, color=RED, ls=":", label=f"верхняя граница IQR = {hi:.1f}")
    for x, text in (marks or {}).items():
        ax.axvline(x, color="black", ls="--", lw=1, label=text)
    ax.set(title=title, xlabel=xlabel, ylabel="число компаний", xlim=(left, None))
    ax.legend()
    fig.tight_layout()
    return fig


def corr_heatmap(corr, title):
    fig, ax = plt.subplots(figsize=(14, 11))
    sns.heatmap(
        corr.rename(index=RU, columns=RU), ax=ax, cmap="coolwarm", vmin=-1, vmax=1,
        annot=True, fmt=".2f", annot_kws={"size": 7}, square=True,
        cbar_kws={"label": "коэффициент корреляции", "shrink": 0.8},
    )
    ax.set_title(title, fontsize=14)
    ax.set(xlabel="колонка", ylabel="колонка")
    fig.tight_layout()
    return fig


def pearson_vs_spearman(pairs, title):
    p = pairs.copy()
    p["пара"] = p["колонка 1"].map(RU) + " / " + p["колонка 2"].map(RU)
    y = np.arange(len(p))
    fig, ax = plt.subplots(figsize=(11, 0.55 * len(p) + 1.5))
    ax.barh(y - 0.2, p["pearson"], height=0.4, color=BLUE, label="Pearson")
    ax.barh(y + 0.2, p["spearman"], height=0.4, color=ORANGE, label="Spearman")
    ax.set_yticks(y, p["пара"])
    ax.invert_yaxis()
    ax.axvline(0, color="black", lw=0.8)
    ax.set(title=title, xlabel="коэффициент корреляции", ylabel="пара колонок", xlim=(-1.05, 1.05))
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def scatter_grid(df, pairs, hue="simplified", highlight=None, highlight_on=None):
    labels = {0: "полная форма", 1: "упрощённая форма"}
    fig, axes = plt.subplots(1, len(pairs), figsize=(6.2 * len(pairs), 5.4), squeeze=False)
    for ax, (x, y) in zip(axes[0], pairs, strict=True):
        for val, color in ((0, BLUE), (1, ORANGE)):
            part = df[df[hue] == val]
            ax.scatter(part[x], part[y], s=12, alpha=0.55, color=color, label=labels[val])
        # гиганта отмечаем только там, где он что-то значит, на остальных он сидит у нуля
        if highlight is not None and (highlight_on is None or (x, y) in highlight_on):
            ax.scatter(df.loc[highlight, x], df.loc[highlight, y], s=160, facecolors="none",
                       edgecolors=RED, lw=2, label="самая крупная компания")
        # symlog: ноль и минусы не теряются, в отличие от обычного log
        ax.set_xscale("symlog", linthresh=10)
        ax.set_yscale("symlog", linthresh=10)
        ax.set(xlabel=f"{RU[x]}, тыс. руб.", ylabel=f"{RU[y]}, тыс. руб.",
               title=f"{RU[x]} vs {RU[y]}")
        ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig


def giant_effect(df, x, y, giant):
    rest = df.drop(index=giant)
    r_all = df[[x, y]].corr().iloc[0, 1]
    r_rest = rest[[x, y]].corr().iloc[0, 1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8))
    a1.scatter(rest[x], rest[y], s=10, alpha=0.5, color=BLUE, label="остальные 999")
    a1.scatter(df.loc[giant, x], df.loc[giant, y], s=120, color=RED, label="одна компания-гигант")
    a1.set(title=f"Все компании: Pearson = {r_all:.2f}",
           xlabel=f"{RU[x]}, тыс. руб.", ylabel=f"{RU[y]}, тыс. руб.")
    a1.legend()
    a2.scatter(rest[x], rest[y], s=10, alpha=0.5, color=BLUE, label="без гиганта")
    a2.set(title=f"Без одной компании: Pearson = {r_rest:.2f}",
           xlabel=f"{RU[x]}, тыс. руб.", ylabel=f"{RU[y]}, тыс. руб.")
    a2.legend()
    fig.tight_layout()
    return fig


def flags_bar(flags, title):
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.barh(flags.index, flags.values * 100, color=BLUE, label="доля компаний в выборке")
    for i, v in enumerate(flags.values * 100):
        ax.text(v + 0.4, i, f"{v:.1f} %".replace(".", ","), va="center")
    ax.invert_yaxis()
    ax.set(title=title, xlabel="% компаний", ylabel="что проверяли",
           xlim=(0, max(flags.values * 100) * 1.15))
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def geo_scatter(df, title):
    fig, ax = plt.subplots(figsize=(12, 5))
    for val, color, label in ((0, BLUE, "полная форма"), (1, ORANGE, "упрощённая форма")):
        part = df[df["simplified"] == val]
        ax.scatter(part["lon"], part["lat"], s=10, alpha=0.5, color=color, label=label)
    ax.set(title=title, xlabel="долгота", ylabel="широта")
    ax.legend()
    fig.tight_layout()
    return fig
