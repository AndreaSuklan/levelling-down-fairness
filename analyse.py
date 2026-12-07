"""Summarise results/raw.csv into levelling-down tables and figures.

Outputs in results/:
  summary.csv      one row per dataset x setting x method
  per_group.csv    mean change in TPR per group vs the baseline, with 95% CI
  support.csv      which methods ran, failed or had to collapse 3+ groups to 2
  runs.csv         per-split min/max TPR changes (for "how often" counts)
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
from data import read_result

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
BASE = "Baseline (LR)"


def ci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan, np.nan, np.nan
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    h = se * stats.t.ppf(0.975, len(x) - 1)
    return m, m - h, m + h


def main(path=os.path.join(RES, "raw.csv")):
    raw = read_result(path, "python run.py")
    key = ["dataset", "setting", "method"]

    support = (raw.drop_duplicates(key + ["seed"])
               .groupby(key + ["family", "impl"])
               .agg(runs=("seed", "size"), ok=("status", lambda s: (s == "ok").sum()),
                    collapsed=("collapsed", "max"), runtime_s=("runtime", "median"),
                    error=("error", lambda s: next((e for e in s if isinstance(e, str) and e), "")))
               .reset_index())
    support.to_csv(os.path.join(RES, "support.csv"), index=False)

    ok = raw[raw.status == "ok"].copy()
    # per run: min / max TPR over groups, accuracy, TPR ratio
    run = (ok.groupby(key + ["seed"])
           .agg(acc=("acc", "first"), min_tpr=("tpr", "min"), max_tpr=("tpr", "max"),
                max_fpr=("fpr", "max"), min_acc_g=("acc_g", "min"))
           .reset_index())
    run["gap"] = run.max_tpr - run.min_tpr
    run["ratio"] = run.min_tpr / run.max_tpr
    b = run[run.method == BASE].set_index(["dataset", "setting", "seed"])
    for c in ["acc", "min_tpr", "max_tpr", "gap", "ratio", "max_fpr", "min_acc_g"]:
        run["d_" + c] = run[c].values - b.loc[list(zip(run.dataset, run.setting, run.seed)), c].values
    run.to_csv(os.path.join(RES, "runs.csv"), index=False)

    # per group change in TPR vs baseline on the same split
    g = ok[key + ["seed", "group", "tpr", "n_test"]]
    gb = g[g.method == BASE].set_index(["dataset", "setting", "seed", "group"]).tpr
    g = g.assign(d_tpr=g.tpr.values - gb.loc[list(zip(g.dataset, g.setting, g.seed, g.group))].values)
    rows = []
    for (d, s, m, grp), x in g.groupby(key + ["group"]):
        mean, lo, hi = ci(x.d_tpr)
        rows.append(dict(dataset=d, setting=s, method=m, group=grp, n_test=int(x.n_test.mean()),
                         tpr=x.tpr.mean(), d_tpr=mean, lo=lo, hi=hi))
    per_group = pd.DataFrame(rows)
    base_tpr = per_group[per_group.method == BASE].set_index(["dataset", "setting", "group"]).tpr
    per_group["base_tpr"] = base_tpr.loc[list(zip(per_group.dataset, per_group.setting, per_group.group))].values
    per_group.to_csv(os.path.join(RES, "per_group.csv"), index=False)

    # summary and labels
    out = []
    for (d, s, m), x in run.groupby(key):
        pg = per_group[(per_group.dataset == d) & (per_group.setting == s) & (per_group.method == m)]
        down = pg[pg.hi < 0].group.tolist()
        up = pg[pg.lo > 0].group.tolist()
        if m == BASE:
            label = "-"
        elif up and down:
            label = "mixed"
        elif down:
            label = "levelling down"
        elif up:
            label = "levelling up"
        else:
            label = "no significant change"
        dmin, dmin_lo, dmin_hi = ci(x.d_min_tpr)
        dgap = ci(x.d_gap)
        verdict = "-" if m == BASE else ("better" if dmin_lo > 0 else "worse" if dmin_hi < 0 else "unchanged")
        out.append(dict(dataset=d, setting=s, method=m, splits=len(x),
                        acc=x.acc.mean(), d_acc=x.d_acc.mean(),
                        min_tpr=x.min_tpr.mean(), d_min_tpr=dmin, d_min_lo=dmin_lo, d_min_hi=dmin_hi,
                        max_tpr=x.max_tpr.mean(), d_max_tpr=x.d_max_tpr.mean(),
                        gap=x.gap.mean(), d_gap=dgap[0], d_ratio=x.d_ratio.mean(),
                        d_max_fpr=x.d_max_fpr.mean(), min_acc_g=x.min_acc_g.mean(),
                        d_min_acc_g=x.d_min_acc_g.mean(),
                        # flag TPR gains driven by FPR increases
                        fpr_flag=bool(m != BASE and x.d_max_fpr.mean() > 0.10),
                        share_runs_min_down=(x.d_min_tpr < 0).mean(),
                        share_runs_max_down=(x.d_max_tpr < 0).mean(),
                        groups_down=";".join(map(str, down)), groups_up=";".join(map(str, up)),
                        label=label, min_fairness=verdict))
    summary = pd.DataFrame(out)
    summary.to_csv(os.path.join(RES, "summary.csv"), index=False)
    return summary, per_group, support, run


if __name__ == "__main__":
    summary, *_ = main()
    pd.set_option("display.width", 250, "display.max_rows", 200)
    print(summary[["dataset", "setting", "method", "acc", "d_acc", "min_tpr", "d_min_tpr",
                   "d_max_tpr", "d_gap", "label", "min_fairness"]].round(3).to_string(index=False))
