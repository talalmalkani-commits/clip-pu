"""Core CLiP-PU algorithm (Algorithm 1 of the paper).

Notation: s = recorded label (1 = labelled positive, 0 = unlabelled), x_D = deployable features,
x_C = privileged (consequence) features used only in training, z = (group, time) cell.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold

LGB_PARAMS = dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=50, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, n_jobs=-1)


def estimate_labelling_frequency(s_train, group_train, time_train, s_ref, group_ref, w_train=None, w_ref=None,
                                 M=1.0, lower=0.05):
    """c(g,t) = p(s=1 | g,t) / (M * p(s=1 | g, reference period)), clipped to [lower, 1]  (Eq. 13).

    Returns per-row c for the training rows and a dict {(g,t): c}."""
    w_train = np.ones(len(s_train)) if w_train is None else np.asarray(w_train, float)
    w_ref = np.ones(len(s_ref)) if w_ref is None else np.asarray(w_ref, float)
    ref = pd.DataFrame(dict(s=s_ref, g=group_ref, w=w_ref))
    ref_prev = (ref.s * ref.w).groupby(ref.g).sum() / ref.w.groupby(ref.g).sum()
    tr = pd.DataFrame(dict(s=s_train, g=group_train, t=time_train, w=w_train))
    obs = (tr.s * tr.w).groupby([tr.g, tr.t]).sum() / tr.w.groupby([tr.g, tr.t]).sum()
    c = {k: float(np.clip(v / (M * ref_prev[k[0]]), lower, 1.0)) for k, v in obs.items()}
    return np.array([c[(g, t)] for g, t in zip(tr.g, tr.t)]), c


def cross_fit_helper(X_priv, s, seed=0, k=5, params=None):
    """Out-of-fold Helper scores h_hat = P(s=1 | x_D, x_C, z) (Eq. 4). No row is scored by a model that saw its label."""
    params = dict(LGB_PARAMS, **(params or {}))
    oof = np.zeros(len(s))
    for f, (a, b) in enumerate(StratifiedKFold(k, shuffle=True, random_state=seed).split(X_priv, s)):
        m = lgb.LGBMClassifier(random_state=seed + f, **params).fit(X_priv.iloc[a], s[a])
        oof[b] = m.predict_proba(X_priv.iloc[b])[:, 1]
    return np.clip(oof, 1e-4, 1 - 1e-4)


def soft_targets(s, h_hat, c_hat, lam=0.5):
    """Soft PU targets (Eqs. 5-6): t = (1-lam)[s + (1-s) q] + lam * min(1, h/c), with q = min(1, (1-c)/c * h/(1-h)).
    Labelled positives keep a target of at least 0.5 when lam > 0 (1 when lam = 0)."""
    s = np.asarray(s, float)
    q = np.clip((1 - c_hat) / c_hat * h_hat / (1 - h_hat), 0, 1)
    t = (1 - lam) * (s + (1 - s) * q) + lam * np.clip(h_hat / c_hat, 0, 1)
    return np.where(s == 1, np.maximum(t, 0.5 if lam > 0 else 1.0), t)


def clipping_diagnostics(h_hat, c_hat, w=None):
    """Share of rows where the Helper exceeds the labelling frequency, and the clipping mass E[(h/c - 1)+]
    (the term beta of Theorem 1)."""
    w = np.ones(len(h_hat)) if w is None else w
    return dict(share_clipped=float(np.average(h_hat > c_hat, weights=w)),
                clip_mass=float(np.average(np.maximum(h_hat / c_hat - 1, 0), weights=w)))


class CLiPPU:
    """Helper model on privileged features -> soft PU targets -> Final model on deployable features only.

    final_learner: any object with fit(X, y) for targets in [0, 1] (default: LightGBM with cross-entropy objective)."""

    def __init__(self, lam=0.5, k_folds=5, seed=0, final_learner=None, helper_params=None):
        self.lam, self.k, self.seed, self.helper_params = lam, k_folds, seed, helper_params
        self.final = final_learner or lgb.LGBMRegressor(objective="cross_entropy", random_state=seed, **LGB_PARAMS)

    def fit(self, X_deploy, X_priv, s, c_hat):
        self.h_hat_ = cross_fit_helper(X_priv, np.asarray(s), self.seed, self.k, self.helper_params)
        self.targets_ = soft_targets(s, self.h_hat_, np.asarray(c_hat, float), self.lam)
        self.diagnostics_ = clipping_diagnostics(self.h_hat_, np.asarray(c_hat, float))
        self.final.fit(X_deploy, self.targets_)
        return self

    def predict_proba(self, X_deploy):
        p = self.final.predict(X_deploy)
        return np.clip(p, 0, 1)
