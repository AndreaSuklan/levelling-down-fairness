"""Side-by-side table: Friedler et al.'s published numbers vs the reproduction,
for 2 groups and, where available, 3+ groups.

Needs results/summary.csv (analyse.py) and results/friedler_minfair.csv (friedler_compare.py).
Writes results/friedler_vs_reproduction.csv and prints a Markdown table.

Methods that both studies ran:
  baseline logistic regression   "LR"          -> "Baseline (LR)"
  Feldman et al. repair + LR     "Feldman-LR"  -> "Disparate impact remover"
  Kamishima prejudice remover    "Kamishima"   -> "Prejudice remover" (eta = 1)
"""
import os
import pandas as pd
from data import read_result

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
PAIRS = [("Logistic regression (baseline)", "LR", "Baseline (LR)"),
         ("Disparate impact remover + LR (Feldman)", "Feldman-LR", "Disparate impact remover"),
         ("Prejudice remover, eta = 1 (Kamishima)", "Kamishima", "Prejudice remover")]
LABEL = {"levelling down": "down", "levelling up": "up", "mixed": "mixed",
         "no significant change": "none", "-": "-"}


def main():
    repro = read_result(os.path.join(RES, "summary.csv"), "python analyse.py")
    theirs = read_result(os.path.join(RES, "friedler_minfair.csv"), "python friedler_compare.py")
    rows = []
    for setting in ("binary", "multi"):
        for ds in ("adult", "compas", "german"):
            for name, t, o in PAIRS:
                ft = theirs[(theirs.dataset == ds) & (theirs.setting == setting) & (theirs.algorithm == t)]
                fo = repro[(repro.dataset == ds) & (repro.setting == setting) & (repro.method == o)]
                if ft.empty or fo.empty:
                    continue
                ft, fo = ft.iloc[0], fo.iloc[0]
                rows.append(dict(setting=setting, dataset=ds, method=name,
                                 acc_theirs=ft.acc, acc_repro=fo.acc,
                                 min_tpr_theirs=ft.min_tpr, min_tpr_repro=fo.min_tpr,
                                 d_min_tpr_theirs=ft.get("d_min_tpr"), d_min_tpr_repro=fo.get("d_min_tpr"),
                                 label_theirs=LABEL[ft.label], label_repro=LABEL[fo.label],
                                 agree=LABEL[ft.label] == LABEL[fo.label]))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "friedler_vs_reproduction.csv"), index=False)
    return out


def markdown(out):
    f = lambda v, pp=False: "" if pd.isna(v) else (f"{v * 100:+.1f}" if pp else f"{v:.3f}")
    lines = ["| Groups | Dataset | Method | Accuracy (F / R) | Min TPR (F / R) "
             "| Change in min TPR, pp (F / R) | Label (F / R) |", "|" + " --- |" * 7]
    for _, r in out.iterrows():
        lines.append(f"| {'2' if r.setting == 'binary' else '3+'} | {r.dataset} | {r.method} "
                     f"| {f(r.acc_theirs)} / {f(r.acc_repro)} | {f(r.min_tpr_theirs)} / {f(r.min_tpr_repro)} "
                     f"| {f(r.d_min_tpr_theirs, True)} / {f(r.d_min_tpr_repro, True)} "
                     f"| {r.label_theirs} / {r.label_repro} |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(markdown(main()))
