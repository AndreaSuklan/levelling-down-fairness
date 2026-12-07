"""Result figures from results/summary.csv and results/friedler_minfair.csv."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from data import read_result
from methods import METHODS

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
BASE = "Baseline (LR)"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
C_MIN, C_MAX = "#2a78d6", "#eb6834"
FAMILY = {"pre": ("Pre-processing", "#2a78d6"), "in": ("In-processing", "#eb6834"),
          "post": ("Post-processing", "#1baf7a")}
DATASETS = [("adult", "Adult (race)"), ("compas", "COMPAS (race)"), ("german", "German credit (age)")]
SETTINGS = [("binary", "2 groups"), ("multi", "3+ groups")]
ORDER = [m for m in METHODS if m != BASE]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})


def levelling(summary):
    fig, axes = plt.subplots(3, 2, figsize=(10, 12), sharey=True, sharex=True)
    ypos = {m: i for i, m in enumerate(ORDER[::-1])}
    for r, (d, dl) in enumerate(DATASETS):
        for c, (s, sl) in enumerate(SETTINGS):
            ax = axes[r, c]
            x = summary[(summary.dataset == d) & (summary.setting == s) & (summary.method != BASE)]
            ax.axvline(0, color=INK2, lw=1)
            ax.grid(axis="x", color=GRID, lw=0.8)
            for _, row in x.iterrows():
                y = ypos[row.method]
                ax.plot([row.d_min_tpr * 100, row.d_max_tpr * 100], [y, y], color=GRID, lw=2, zorder=1)
                ax.scatter(row.d_max_tpr * 100, y, s=40, color=C_MAX, zorder=3, edgecolor="white", lw=1.5)
                ax.scatter(row.d_min_tpr * 100, y, s=40, color=C_MIN, zorder=4, edgecolor="white", lw=1.5)
            ax.set_title(f"{dl}, {sl}", loc="left", color=INK, fontsize=10)
            ax.set_yticks(list(ypos.values()), list(ypos.keys()))
            if r == 2:
                ax.set_xlabel("Change in TPR vs baseline (percentage points)")
    handles = [plt.Line2D([], [], marker="o", ls="", color=C_MIN, label="Worst-off group (min TPR)"),
               plt.Line2D([], [], marker="o", ls="", color=C_MAX, label="Best-off group (max TPR)")]
    fig.suptitle("Blue left of zero = the worst-off group got worse (levelling down under min-fairness)",
                 x=0.01, y=0.995, ha="left", fontsize=11, color=INK)
    fig.legend(handles=handles, loc="upper left", ncol=2, frameon=False, bbox_to_anchor=(0.01, 0.975))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(RES, "fig_levelling.png"), dpi=160)


def tradeoff(summary):
    fig, axes = plt.subplots(3, 2, figsize=(10, 11))
    fam = {m: METHODS[m][0] for m in METHODS}
    for r, (d, dl) in enumerate(DATASETS):
        for c, (s, sl) in enumerate(SETTINGS):
            ax = axes[r, c]
            x = summary[(summary.dataset == d) & (summary.setting == s)]
            ax.grid(color=GRID, lw=0.8)
            for _, row in x.iterrows():
                if row.method == BASE:
                    ax.scatter(row.acc, row.min_tpr, marker="D", s=60, color=INK, zorder=5)
                    ax.annotate("baseline", (row.acc, row.min_tpr), xytext=(5, 4),
                                textcoords="offset points", color=INK, fontsize=8)
                else:
                    ax.scatter(row.acc, row.min_tpr, s=40, color=FAMILY[fam[row.method]][1],
                               edgecolor="white", lw=1.5, zorder=4)
                    ax.annotate(str(ORDER.index(row.method) + 1), (row.acc, row.min_tpr), xytext=(4, -9),
                                textcoords="offset points", color=INK2, fontsize=7)
            ax.set_title(f"{dl}, {sl}", loc="left", color=INK, fontsize=10)
            ax.set_xlabel("Accuracy"); ax.set_ylabel("Min TPR over groups")
    handles = [plt.Line2D([], [], marker="o", ls="", color=col, label=lab) for lab, col in FAMILY.values()]
    handles.append(plt.Line2D([], [], marker="D", ls="", color=INK, label="Baseline"))
    fig.legend(handles=handles, loc="upper left", ncol=4, frameon=False, bbox_to_anchor=(0.01, 0.975))
    key = "   ".join(f"{i + 1} {m}" for i, m in enumerate(ORDER))
    fig.text(0.01, 0.005, key, fontsize=6.5, color=INK2, wrap=True)
    fig.suptitle("Accuracy vs min-fairness: up and right is better on both", x=0.01, y=0.995,
                 ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(os.path.join(RES, "fig_tradeoff.png"), dpi=160)


def friedler_levelling(fr):
    """Friedler et al.'s published runs (2 groups) re-scored under min-fairness:
    change in min and max TPR vs the matching unconstrained classifier."""
    keep = ["Feldman-LR", "Feldman-SVM", "Feldman-GaussianNB", "Feldman-DecisionTree",
            "Kamishima", "Calders", "ZafarFairness", "ZafarAccuracy"]
    names = {"Feldman-LR": "Feldman + LR", "Feldman-SVM": "Feldman + SVM",
             "Feldman-GaussianNB": "Feldman + naive Bayes", "Feldman-DecisionTree": "Feldman + tree",
             "Kamishima": "Kamishima (eta 1)", "Calders": "Calders",
             "ZafarFairness": "Zafar (fairness)", "ZafarAccuracy": "Zafar (accuracy)"}
    ypos = {m: i for i, m in enumerate(keep[::-1])}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    for ax, (d, dl) in zip(axes, DATASETS):
        x = fr[(fr.dataset == d) & (fr.setting == "binary") & fr.algorithm.isin(keep)]
        ax.axvline(0, color=INK2, lw=1)
        ax.grid(axis="x", color=GRID, lw=0.8)
        for _, r in x.iterrows():
            y = ypos[r.algorithm]
            ax.plot([r.d_min_tpr * 100, r.d_max_tpr * 100], [y, y], color=GRID, lw=2, zorder=1)
            ax.scatter(r.d_max_tpr * 100, y, s=40, color=C_MAX, zorder=3, edgecolor="white", lw=1.5)
            ax.scatter(r.d_min_tpr * 100, y, s=40, color=C_MIN, zorder=4, edgecolor="white", lw=1.5)
        ax.set_title(dl, loc="left", color=INK, fontsize=10)
        ax.set_yticks(list(ypos.values()), [names[m] for m in ypos])
        ax.set_xlabel("Change in TPR vs unconstrained (pp)")
    handles = [plt.Line2D([], [], marker="o", ls="", color=C_MIN, label="Worst-off group (min TPR)"),
               plt.Line2D([], [], marker="o", ls="", color=C_MAX, label="Best-off group (max TPR)")]
    fig.suptitle("Friedler et al.'s published results, 2 groups, re-scored under min-fairness",
                 x=0.01, y=0.995, ha="left", fontsize=11, color=INK)
    fig.legend(handles=handles, loc="upper left", ncol=2, frameon=False, bbox_to_anchor=(0.01, 0.93))
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(os.path.join(RES, "fig_friedler_levelling.png"), dpi=160)


if __name__ == "__main__":
    summary = read_result(os.path.join(RES, "summary.csv"), "python analyse.py")
    levelling(summary)
    tradeoff(summary)
    friedler_levelling(read_result(os.path.join(RES, "friedler_minfair.csv"), "python friedler_compare.py"))
    print("figures written")
