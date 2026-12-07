"""Fairness methods, each wrapped as

    fit_predict(Xtr, ytr, gtr, Xte, gte, ctx) -> 0/1 predictions on the test set

Xtr/Xte are standardised numpy arrays, gtr/gte are group labels (strings).
ctx carries the privileged group, the random seed and the feature names.
NotSupported is raised when a method cannot handle the given groups.
"""
import logging
import os
import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

# Hide expected library warnings (deprecations, convergence); errors are still reported
warnings.filterwarnings("ignore")
os.environ.setdefault("PYTHONWARNINGS", "ignore")  # prejudice remover trains in a subprocess
# AIF360 logs a notice for each optional dependency it cannot import (TensorFlow, inFairness)
logging.getLogger().addFilter(lambda r: "will be unavailable" not in r.getMessage())


class NotSupported(Exception):
    pass


def _lr(seed=0):
    return LogisticRegression(max_iter=2000, random_state=seed)


# --------------------------------------------------------------------- baseline
def baseline(Xtr, ytr, gtr, Xte, gte, ctx):
    return _lr(ctx["seed"]).fit(Xtr, ytr).predict(Xte)


# ---------------------------------------------------------------- postprocessing
def _threshold(constraint):
    def run(Xtr, ytr, gtr, Xte, gte, ctx):
        """Group-specific thresholds (Hardt et al. 2016), Fairlearn."""
        from fairlearn.postprocessing import ThresholdOptimizer
        base = _lr(ctx["seed"]).fit(Xtr, ytr)
        to = ThresholdOptimizer(estimator=base, constraints=constraint, prefit=True,
                                predict_method="predict_proba", objective="accuracy_score")
        to.fit(Xtr, ytr, sensitive_features=gtr)
        return to.predict(Xte, sensitive_features=gte, random_state=ctx["seed"])
    return run


# ------------------------------------------------------------------ preprocessing
def disparate_impact_remover(Xtr, ytr, gtr, Xte, gte, ctx, level=1.0):
    """Feldman et al. (2015) repair of numeric features (custom implementation).

    Each group's quantile function is moved to the median across groups.
    """
    Xtr, Xte = Xtr.copy(), Xte.copy()
    groups = np.unique(gtr)
    qs = np.linspace(0, 1, 101)
    for j in range(Xtr.shape[1]):
        col = Xtr[:, j]
        if len(np.unique(col)) <= 2:          # leave one-hot columns alone
            continue
        qf = {g: np.quantile(col[gtr == g], qs) for g in groups}
        target = np.median(np.vstack(list(qf.values())), axis=0)
        for X, G in ((Xtr, gtr), (Xte, gte)):
            for g in groups:
                m = G == g
                ranks = np.interp(X[m, j], qf[g], qs)   # value -> quantile within group
                repaired = np.interp(ranks, qs, target)
                X[m, j] = (1 - level) * X[m, j] + level * repaired
    return _lr(ctx["seed"]).fit(Xtr, ytr).predict(Xte)


def proxy_removal(Xtr, ytr, gtr, Xte, gte, ctx, thresh=0.1):
    """Drop features with |correlation| >= thresh with any group (one-vs-rest)."""
    keep = []
    for j in range(Xtr.shape[1]):
        col = Xtr[:, j]
        if col.std() == 0:
            continue
        r = max(abs(np.corrcoef(col, (gtr == g).astype(float))[0, 1]) for g in np.unique(gtr))
        if r < thresh:
            keep.append(j)
    ctx["log"]["dropped"] = [ctx["features"][j] for j in range(Xtr.shape[1]) if j not in keep]
    return _lr(ctx["seed"]).fit(Xtr[:, keep], ytr).predict(Xte[:, keep])


def _aif_dataset(X, y, s_bin, extra_prot=None):
    """AIF360 BinaryLabelDataset with protected column 's' (1 = privileged)."""
    from aif360.datasets import BinaryLabelDataset
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
    df["s"] = s_bin.astype(float)
    prot = ["s"]
    if extra_prot is not None:
        for name, col in extra_prot.items():
            df[name] = col.astype(float)
        prot = list(extra_prot)
    df["y"] = y.astype(float)
    return BinaryLabelDataset(df=df, label_names=["y"], protected_attribute_names=prot,
                              favorable_label=1.0, unfavorable_label=0.0)


def _binary_only(gtr, gte, ctx):
    """Binary-only AIF360 methods: with 3+ groups the only option is privileged vs rest."""
    ctx["log"]["collapsed_to_binary"] = len(np.unique(gtr)) > 2
    return (gtr == ctx["priv"]).astype(int), (gte == ctx["priv"]).astype(int)


def _patch_lfr():
    """AIF360 0.6.1 passes disp= to scipy's fmin_l_bfgs_b, which newer SciPy rejects."""
    from aif360.algorithms.preprocessing import lfr as mod
    if getattr(mod.optim, "_patched", False):
        return
    import types, scipy.optimize as so
    orig = so.fmin_l_bfgs_b
    def fmin(*a, disp=None, **k):
        return orig(*a, **k)
    mod.optim = types.SimpleNamespace(fmin_l_bfgs_b=fmin, _patched=True)


def lfr(Xtr, ytr, gtr, Xte, gte, ctx):
    """Learning Fair Representations (Zemel et al. 2013), AIF360."""
    from aif360.algorithms.preprocessing import LFR
    _patch_lfr()
    btr, bte = _binary_only(gtr, gte, ctx)
    dtr, dte = _aif_dataset(Xtr, ytr, btr), _aif_dataset(Xte, np.zeros(len(Xte)), bte)
    model = LFR(unprivileged_groups=[{"s": 0}], privileged_groups=[{"s": 1}],
                k=5, Ax=0.01, Ay=1.0, Az=50.0, verbose=0, seed=ctx["seed"])
    model.fit(dtr, maxiter=3000, maxfun=3000)
    Ztr, Zte = model.transform(dtr).features, model.transform(dte).features
    return _lr(ctx["seed"]).fit(Ztr, ytr).predict(Zte)


# ------------------------------------------------------------------- inprocessing
def _reduction(kind, constraint_name):
    def run(Xtr, ytr, gtr, Xte, gte, ctx):
        """Agarwal et al. (2018) reductions, Fairlearn."""
        from fairlearn import reductions as R
        c = {"tpr": R.TruePositiveRateParity, "dp": R.DemographicParity,
             "eo": R.EqualizedOdds}[constraint_name]()
        if kind == "expgrad":
            m = R.ExponentiatedGradient(_lr(ctx["seed"]), constraints=c, eps=0.01)
        else:
            m = R.GridSearch(_lr(ctx["seed"]), constraints=c, grid_size=20)
        m.fit(Xtr, ytr, sensitive_features=gtr)
        if kind == "expgrad":
            return m.predict(Xte, random_state=ctx["seed"])
        return m.predict(Xte)
    return run


def adversarial_debiasing(Xtr, ytr, gtr, Xte, gte, ctx, alpha=1.0, steps=3000, batch_size=256, lr=0.01):
    """Zhang et al. (2018) adversarial debiasing, Fairlearn (PyTorch backend).

    Linear predictor and linear softmax adversary (equalized odds).
    Epochs are set to give about `steps` gradient steps per dataset.
    """
    import math
    import torch
    from fairlearn.adversarial import AdversarialFairnessClassifier
    torch.set_num_threads(1)                      # parallelism is handled by run.py
    epochs = math.ceil(steps / math.ceil(len(ytr) / batch_size))
    model = AdversarialFairnessClassifier(
        backend="torch", predictor_model=[], adversary_model=[],
        constraints="equalized_odds", alpha=alpha, learning_rate=lr,
        epochs=epochs, batch_size=batch_size, shuffle=True, random_state=ctx["seed"])
    model.fit(Xtr, ytr, sensitive_features=gtr)
    return np.asarray(model.predict(Xte)).astype(int)


def prejudice_remover(Xtr, ytr, gtr, Xte, gte, ctx, eta=1.0):
    """Kamishima et al. (2012) prejudice remover, AIF360.

    LR plus eta * mutual information(prediction, group); eta = 1 as in Friedler et al.
    Binary attribute only: 3+ groups are collapsed to privileged vs rest.
    """
    from aif360.algorithms.inprocessing import PrejudiceRemover
    btr, bte = _binary_only(gtr, gte, ctx)
    dtr, dte = _aif_dataset(Xtr, ytr, btr), _aif_dataset(Xte, np.zeros(len(Xte)), bte)
    model = PrejudiceRemover(eta=eta, sensitive_attr="s", class_attr="y").fit(dtr)
    return model.predict(dte).labels.ravel().astype(int)


def meta_fair(Xtr, ytr, gtr, Xte, gte, ctx):
    """Celis et al. (2019) meta-algorithm, statistical rate with tau = 0.8.

    Uses AIF360's celisMeta core directly: the MetaFairClassifier wrapper keeps the
    protected column among the features and fails to fit.
    """
    from aif360.algorithms.inprocessing.celisMeta.StatisticalRate import StatisticalRate
    btr, bte = _binary_only(gtr, gte, ctx)
    f = StatisticalRate().getModel(0.8, Xtr, np.where(ytr == 1, 1, -1), btr, ctx["seed"])
    return (f(Xte) > 0).astype(int)


def gerryfair(Xtr, ytr, gtr, Xte, gte, ctx, gamma=0.05):
    """Kearns et al. (2018) GerryFair, AIF360, false-negative-rate audit.

    Groups are passed as one-hot protected columns; gamma = allowed unfairness.
    """
    from aif360.algorithms.inprocessing import GerryFairClassifier
    groups = np.unique(gtr)
    prot_tr = {f"g_{i}": (gtr == g) for i, g in enumerate(groups)}
    prot_te = {f"g_{i}": (gte == g) for i, g in enumerate(groups)}
    if len(groups) == 2:   # one column suffices
        prot_tr = {"g_0": prot_tr["g_0"]}; prot_te = {"g_0": prot_te["g_0"]}
    dtr = _aif_dataset(Xtr, ytr, np.zeros(len(Xtr)), prot_tr)
    dte = _aif_dataset(Xte, np.zeros(len(Xte)), np.zeros(len(Xte)), prot_te)
    m = GerryFairClassifier(C=10, printflag=False, gamma=gamma, fairness_def="FN", max_iters=100)
    m.fit(dtr, early_termination=False)
    return m.predict(dte, threshold=0.5).labels.ravel().astype(int)


def decoupling(Xtr, ytr, gtr, Xte, gte, ctx):
    """Decoupled classifiers (Dwork et al. 2018), simplified: one LR per group,
    threshold 0.5, no joint threshold search."""
    out = np.zeros(len(Xte), dtype=int)
    for g in np.unique(gtr):
        mtr, mte = gtr == g, gte == g
        if mte.sum() == 0:
            continue
        if len(np.unique(ytr[mtr])) < 2:
            out[mte] = ytr[mtr][0]
        else:
            out[mte] = _lr(ctx["seed"]).fit(Xtr[mtr], ytr[mtr]).predict(Xte[mte])
    return out


METHODS = {
    "Baseline (LR)":                 ("-", "sklearn", baseline),
    "Thresholds, equal opportunity": ("post", "Fairlearn", _threshold("true_positive_rate_parity")),
    "Thresholds, demographic parity": ("post", "Fairlearn", _threshold("demographic_parity")),
    "Disparate impact remover":      ("pre", "custom", disparate_impact_remover),
    "Proxy removal":                 ("pre", "custom", proxy_removal),
    "Learning fair representations": ("pre", "AIF360", lfr),
    "ExpGrad, equal opportunity":    ("in", "Fairlearn", _reduction("expgrad", "tpr")),
    "ExpGrad, demographic parity":   ("in", "Fairlearn", _reduction("expgrad", "dp")),
    "Grid search, equal opportunity": ("in", "Fairlearn", _reduction("grid", "tpr")),
    "Adversarial debiasing":         ("in", "Fairlearn", adversarial_debiasing),
    "Prejudice remover":             ("in", "AIF360", prejudice_remover),
    "Meta-algorithm (Celis)":        ("in", "AIF360", meta_fair),
    "GerryFair (gamma 0.05)":        ("in", "AIF360", gerryfair),
    "GerryFair (gamma 0.01)":        ("in", "AIF360", lambda *a: gerryfair(*a, gamma=0.01)),
    "Decoupling":                    ("in", "custom", decoupling),
}
