"""Run every method on every dataset with binary and 3+ protected groups.

Writes results/raw.csv with one row per (dataset, setting, split, method, group).
Usage: python run.py [--splits 10] [--jobs 4] [--datasets adult compas german]
"""
import argparse, os, signal, time, traceback
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from data import LOADERS
from methods import METHODS, NotSupported

HERE = os.path.dirname(os.path.abspath(__file__))
TIMEOUT = 1200  # seconds per run; needs SIGALRM (not available on Windows)
HAS_ALARM = hasattr(signal, "SIGALRM")


class Timeout(Exception):
    pass


def _alarm(*_):
    raise Timeout()


def group_metrics(y, yhat, g):
    rows = []
    for grp in np.unique(g):
        m = g == grp
        yy, pp = y[m], yhat[m]
        rows.append(dict(group=grp, n_test=int(m.sum()), n_pos=int(yy.sum()),
                         tpr=pp[yy == 1].mean() if (yy == 1).any() else np.nan,
                         fpr=pp[yy == 0].mean() if (yy == 0).any() else np.nan,
                         sel=pp.mean(), acc_g=(pp == yy).mean()))
    return rows


def one_run(ds_name, setting, seed, method):
    ds = LOADERS[ds_name]()
    X, y = ds["X"].values, ds["y"]
    g = ds["s_bin"] if setting == "binary" else ds["s_multi"]
    # 2/3 train, 1/3 test (Friedler et al.), stratified by group x label
    idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=1/3, random_state=seed,
                                      stratify=np.char.add(g.astype(str), y.astype(str)))
    sc = StandardScaler().fit(X[idx_tr])
    Xtr, Xte = sc.transform(X[idx_tr]), sc.transform(X[idx_te])
    ytr, yte, gtr, gte = y[idx_tr], y[idx_te], g[idx_tr], g[idx_te]
    # privileged group for binary-only methods (3+ groups: highest favourable rate)
    priv = ds["priv"] if setting == "binary" else pd.Series(ytr).groupby(gtr).mean().idxmax()
    ctx = dict(seed=seed, priv=priv, features=list(ds["X"].columns), log={})
    family, impl, fn = METHODS[method]
    base = dict(dataset=ds_name, setting=setting, seed=seed, method=method, family=family, impl=impl,
                n_groups=len(np.unique(g)))
    t0 = time.time()
    if HAS_ALARM:
        signal.signal(signal.SIGALRM, _alarm); signal.alarm(TIMEOUT)
    try:
        yhat = np.asarray(fn(Xtr, ytr, gtr, Xte, gte, ctx)).astype(int)
        status, err = "ok", ""
    except Timeout:
        status, err, yhat = "timeout", f">{TIMEOUT}s", None
    except NotSupported as e:
        status, err, yhat = "not supported", str(e), None
    except Exception as e:
        status, err, yhat = "error", f"{type(e).__name__}: {e}"[:300], None
        traceback.print_exc()
    finally:
        if HAS_ALARM:
            signal.alarm(0)
    base.update(status=status, error=err, runtime=round(time.time() - t0, 2),
                collapsed=ctx["log"].get("collapsed_to_binary", False),
                dropped=";".join(ctx["log"].get("dropped", [])))
    if yhat is None:
        return [base]
    base["acc"] = (yhat == yte).mean()
    return [{**base, **r} for r in group_metrics(yte, yhat, gte)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--datasets", nargs="+", default=list(LOADERS))
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "raw.csv"))
    a = ap.parse_args()
    for d in a.datasets:   # download before starting workers
        LOADERS[d]()
    jobs = [(d, s, k, m) for d in a.datasets for s in ("binary", "multi")
            for k in range(a.splits) for m in a.methods]
    print(f"{len(jobs)} runs")
    out = Parallel(n_jobs=a.jobs, verbose=5)(delayed(one_run)(*j) for j in jobs)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    pd.DataFrame([r for rows in out for r in rows]).to_csv(a.out, index=False)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
