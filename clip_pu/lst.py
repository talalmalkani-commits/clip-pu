"""Leakage signature test (LST, Sect. 3.2 of the paper).

A feature set F is suspected to contain consequences of the label if its discrimination between labelled positives
and unlabelled examples grows with the time since labelling faster than that of a reference set R of pre-existing
features. D = beta_F - beta_R, where beta is the least-squares slope of AUC against the midpoint of each
time-since-labelling bin (Eq. 2). The one-sided p-value is the share of design-based bootstrap replicates
(resampling within strata) with D* <= 0. With age_matched=True, unlabelled examples are reweighted in each bin so
that their age distribution matches the positives of that bin (removes the age confound).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

BINS = {"0-1 y": (0, 1), "2-3 y": (2, 3), "4-6 y": (4, 6), "7+ y": (7, 200)}
MIDS = np.array([0.5, 2.5, 5.0, 9.0])


def _bin_auc(y, p, w, bmask, age=None):
    neg = y == 0; w = w.copy()
    if age is not None:
        pa = pd.Series(w[bmask]).groupby(age[bmask]).sum(); pa /= pa.sum()
        na = pd.Series(w[neg]).groupby(age[neg]).sum(); na /= na.sum()
        ratio = (pa / na).reindex(range(age.max() + 1)).fillna(0).values
        w = np.where(neg, w * ratio[age], w)
    m = (neg | bmask) & (w > 0)
    return roc_auc_score(y[m], p[m], sample_weight=w[m])


def _slopes(y, scores, w, masks, age):
    return {k: np.polyfit(MIDS, [_bin_auc(y, p, w, b, age) for b in masks], 1)[0] for k, p in scores.items()}


def leakage_signature_test(y, score_F, score_R, years_since_label, w=None, strata=None, age=None, n_boot=1000, seed=0):
    """y: 1 = labelled positive, 0 = unlabelled (test data); score_F / score_R: scores of models trained on F / R on other
    data; years_since_label: for positives; w: survey weights; strata: design cells for the bootstrap; age: integer age
    for the age-matched version (None = raw test)."""
    y = np.asarray(y).astype(int); w = np.ones(len(y)) if w is None else np.asarray(w, float)
    ys = np.asarray(years_since_label, float)
    masks = [(y == 1) & (ys >= lo) & (ys <= hi) for lo, hi in BINS.values()]
    age = None if age is None else np.asarray(age).astype(int)
    sc = {"F": np.asarray(score_F), "R": np.asarray(score_R)}
    s0 = _slopes(y, sc, w, masks, age); D = s0["F"] - s0["R"]
    strata = np.zeros(len(y), int) if strata is None else pd.factorize(np.asarray(strata))[0]
    groups = [np.flatnonzero(strata == g) for g in np.unique(strata)]
    rng = np.random.default_rng(seed); boots = []
    for _ in range(n_boot):
        idx = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
        wb = np.bincount(idx, minlength=len(y)).astype(float) * w
        sb = _slopes(y, sc, wb, masks, age); boots.append(sb["F"] - sb["R"])
    boots = np.array(boots)
    return dict(slope_F=s0["F"], slope_R=s0["R"], D=D, ci95=(float(np.quantile(boots, .025)), float(np.quantile(boots, .975))),
                p_one_sided=float(np.mean(boots <= 0)))
