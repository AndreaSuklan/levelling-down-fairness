"""Re-score Friedler et al.'s published results under min-fairness (nothing is re-run).

Reads their per-run files (fairness/results/*.csv) and writes results/friedler_minfair.csv:
accuracy, min TPR, change vs the matching unconstrained classifier on the same split, label.

- COMPAS: their positive class is "recidivism", so their per-group TNR is used as TPR.
- Baselines: Feldman-X -> X, Kamishima -> LR, Calders -> GaussianNB, Zafar -> ZafarBaseline.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "data", "friedler_results")
URL = "https://raw.githubusercontent.com/algofairness/fairness-comparison/master/fairness/results/"
# dataset -> (file prefix, sensitive attribute, column used as TPR, column used as FPR)
DATASETS = {"adult": ("adult_race", "race", "TPR", "FPR"),
            "compas": ("propublica-recidivism_race", "race", "TNR", "FNR"),
            "german": ("german_age", "age", "TPR", "FPR")}
# 3+ groups as in data.py. COMPAS: Asian and Native American are separate in their files and
# cannot be merged without counts, so they are left out of the min.
MULTI_GROUPS = {"adult": ["White", "Black", "Asian-Pac-Islander", "Amer-Indian-Eskimo", "Other"],
                "compas": ["African-American", "Caucasian", "Hispanic", "Other"]}


def _read(name):
    path = os.path.join(RAW, name)
    if not os.path.exists(path):
        os.makedirs(RAW, exist_ok=True)
        pd.read_csv(URL + name).to_csv(path, index=False)
    return pd.read_csv(path)


def baseline_of(alg):
    if alg.startswith("Feldman-"):
        return alg.split("-")[1]
    if alg.startswith("Kamishima"):
        return "LR"
    if alg == "Calders":
        return "GaussianNB"
    if alg.startswith("Zafar"):
        return "ZafarBaseline"
    return None


def group_columns(df, ds, attr, metric, binary):
    """Per-group columns of `metric` for the sensitive attribute `attr`."""
    cols = list(df.columns)
    if binary:   # "0-TPR", "1-TPR", "<attr>-TPR" blocks, one block per sensitive attribute
        i = cols.index(f"{attr}-{metric}")
        return cols[i - 2:i]
    return [f"{g}-{metric}" for g in MULTI_GROUPS[ds]]


def ci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan, np.nan, np.nan
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    h = se * stats.t.ppf(0.975, len(x) - 1)
    return m, m - h, m + h


def score(ds, setting):
    prefix, attr, metric, fmetric = DATASETS[ds]
    if setting == "multi" and ds not in MULTI_GROUPS:
        return []     # their German file has only the two age groups
    df = _read(f"{prefix}_numerical{'-binsensitive' if setting == 'binary' else ''}.csv")
    gcols = group_columns(df, ds, attr, metric, setting == "binary")
    fcols = group_columns(df, ds, attr, fmetric, setting == "binary")
    df = df.copy()
    df["run"] = df["run-id"]          # same run-id = same train/test split for every algorithm
    df["min_tpr"] = df[gcols].min(axis=1)
    df["max_tpr"] = df[gcols].max(axis=1)
    df["max_fpr"] = df[fcols].max(axis=1)
    out = []
    for alg, x in df.groupby("algorithm"):
        b = baseline_of(alg)
        row = dict(dataset=ds, setting=setting, algorithm=alg, baseline=b or "-", splits=len(x),
                   groups=len(gcols), acc=x.accuracy.mean(), min_tpr=x.min_tpr.mean(),
                   max_tpr=x.max_tpr.mean())
        if b is None or b not in set(df.algorithm):
            row["label"] = "-"
            out.append(row)
            continue
        bx = df[df.algorithm == b].set_index("run")
        x = x.set_index("run")
        x = x[x.index.isin(bx.index)]
        d_acc = x.accuracy - bx.accuracy.loc[x.index]
        d_min = x.min_tpr - bx.min_tpr.loc[x.index]
        d_max = x.max_tpr - bx.max_tpr.loc[x.index]
        d_fpr = x.max_fpr - bx.max_fpr.loc[x.index]
        down, up = [], []
        for c in gcols:
            m, lo, hi = ci(x[c] - bx[c].loc[x.index])
            name = c.rsplit("-", 1)[0]
            if setting == "binary":    # their binary files code the privileged group as 1
                name = {"0": "unprivileged", "1": "privileged"}[name[0]]
            (down if hi < 0 else up if lo > 0 else []).append(name)
        label = ("mixed" if up and down else "levelling down" if down else
                 "levelling up" if up else "no significant change")
        m, lo, hi = ci(d_min)
        row.update(d_acc=d_acc.mean(), d_min_tpr=m, d_min_lo=lo, d_min_hi=hi, d_max_tpr=d_max.mean(),
                   d_max_fpr=d_fpr.mean(), fpr_flag=bool(d_fpr.mean() > 0.10),
                   share_runs_min_down=(d_min < 0).mean(), groups_down=";".join(down),
                   groups_up=";".join(up), label=label,
                   min_fairness="better" if lo > 0 else "worse" if hi < 0 else "unchanged")
        out.append(row)
    return out


def main():
    rows = [r for ds in DATASETS for s in ("binary", "multi") for r in score(ds, s)]
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(HERE, "results", "friedler_minfair.csv"), index=False)
    return res


if __name__ == "__main__":
    res = main()
    pd.set_option("display.width", 250, "display.max_rows", 200)
    print(res[["dataset", "setting", "algorithm", "baseline", "splits", "acc", "d_acc", "min_tpr",
               "d_min_tpr", "d_max_tpr", "d_max_fpr", "label", "min_fairness"]].round(3).to_string(index=False))
