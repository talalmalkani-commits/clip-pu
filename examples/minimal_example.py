"""Minimal CLiP-PU example on simulated data (runs in under a minute).
Positives are recorded with a group- and time-specific frequency; one privileged feature is a consequence of the
recorded label and must not be used at deployment."""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from clip_pu import estimate_labelling_frequency, CLiPPU

rng = np.random.default_rng(0); n = 20000
X = pd.DataFrame(rng.normal(size=(n, 5)), columns=[f"x{i}" for i in range(5)])
g = rng.integers(0, 2, n); t = rng.integers(0, 3, n)                      # group and period
y = (rng.random(n) < 1 / (1 + np.exp(-(X.x0 + 0.5 * X.x1 - 3 + 0.3 * g)))).astype(int)
keep = np.where(g == 1, 0.8, 0.4) * np.array([0.6, 0.8, 1.0])[t]           # labelling frequency c(g,t)
s = y * (rng.random(n) < keep)
X_priv = X.assign(consequence=s * rng.normal(2, 1, n) + rng.normal(0, 1, n), g=g, t=t)  # recorded after labelling
ref = t == 2                                                              # reference period
c_hat, cells = estimate_labelling_frequency(s[~ref], g[~ref], t[~ref], s[ref], g[ref], M=1.0)
tr = ~ref
import lightgbm as lgb
model = CLiPPU(seed=0, k_folds=3, helper_params=dict(n_estimators=150), final_learner=lgb.LGBMRegressor(objective='cross_entropy', n_estimators=150, verbose=-1)).fit(X[tr].assign(g=g[tr]), X_priv[tr], s[tr], c_hat)
p = model.predict_proba(X[ref].assign(g=g[ref]))
print("estimated c(g,t):", {k: round(v, 2) for k, v in cells.items()})
print("clipping diagnostics:", model.diagnostics_)
print("AUC against the true labels in the reference period:", round(roc_auc_score(y[ref], p), 3))
