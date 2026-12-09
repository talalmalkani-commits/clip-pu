# R8: clipping stress test (real labels). R9: Theorem 2/3 bounds vs empirical error (semi-synthetic M1, known truth).
import os, sys, numpy as np, pandas as pd
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'run_revision.py')).read().split("# ======================= R1")[0].replace('which = sys.argv[1] if len(sys.argv) > 1 else "all"', 'which = "none"'))
which = sys.argv[1]
from sklearn.model_selection import KFold
LOG = lambda *a: print(*a, flush=True)
ABC = T["A+B+C"]

def sharpen(p, T_):
    z = np.log(p / (1 - p)); return np.clip(1 / (1 + np.exp(-T_ * z)), 1e-4, 1 - 1e-4)

def keep_prob(df, mech, seed):
    rng = np.random.default_rng(seed)
    if mech == "M1 group (sex, race, year)":
        p = np.where(df.SEX == "Boy", 0.85, 0.50) * np.where(df.RACE4.isin(["Black", "Hispanic"]), 0.8, 1.0) * (0.7 + 0.3 * (df.YEAR.clip(upper=2021) - 2016) / 5)
    elif mech == "M2 SES and access":
        p = 0.85 * np.where(df.POOR == "Below poverty", 0.6, 1.0) * np.where(df.INS.isin(["Public", "Uninsured"]), 0.75, 1.0)
    elif mech == "M3 severity":
        p = df.K2Q35C.map({1: 0.45, 2: 0.75, 3: 0.95}).fillna(0.6).values
    elif mech == "M4 instance-dependent":
        z = (0.4 + 0.9 * (df.SEX == "Boy") + 0.8 * (df.K2Q31A == 1) + 0.7 * (df.K2Q36A == 1) - 0.10 * (df.SC_AGE_YEARS - 10)
             - 0.5 * (df.POOR == "Below poverty"))
        p = 1 / (1 + np.exp(-z.values.astype(float)))
    return np.clip(np.asarray(p, float), 0.05, 1.0), rng

def hide(df, y, mech, seed):
    p, rng = keep_prob(df, mech, seed)
    return (y * (rng.random(len(y)) < p)).astype(int)


# ---------------- R8 ----------------
if which == "R8":
    rows = []
    for sd in SEEDS3:
        h0 = helper(sd, s_TR); c = np.clip(c_rows(s_TR, s_VA), 0.05, 1.0)
        for T_ in (1.0, 1.5, 2.0, 3.0, 5.0):
            h = sharpen(h0, T_) if T_ != 1.0 else h0
            p, t = clip_fit(sd, s_TR, s_VA, helper_p=h)
            r = dict(seed=sd, temperature=T_, share_h_gt_c=float(np.average(h > c, weights=TR.W)),
                     share_pos_h_gt_c=float(np.average((h > c)[s_TR == 1], weights=TR.W[s_TR == 1])),
                     clip_mass=float(np.average(np.maximum(h / c - 1, 0), weights=TR.W)),
                     mean_target=float(np.average(t, weights=TR.W)))
            for eo in (False, True):
                thr = thresholds(p, s_VA, eo); m = metrics(s_TE, p[nV:], thr)
                if not eo: r.update({k: m[k] for k in ("AUC", "AUPRC", "ECE", "Brier", "TPR_Girl", "SexGap", "FPR")})
                else: r["SexGap_EO"] = m["SexGap"]
            rows.append(r); LOG("R8", sd, T_, {k: round(v, 4) for k, v in r.items() if isinstance(v, float)})
            pd.DataFrame(rows).to_csv(f"{OUT3}/R8_clipping_by_seed.csv", index=False)
    d = pd.DataFrame(rows); LOG(d.groupby("temperature").mean().round(4).to_string())

# ---------------- R9 ----------------
def oof_fit(X, y, seed, soft, k):
    o = np.zeros(len(X))
    for f, (a, b) in enumerate(KFold(k, shuffle=True, random_state=seed).split(X)):
        m = lgb_fit(X.iloc[a], y[a], seed + f, soft=soft); o[b] = lgb_pred(m, X.iloc[b])
    return np.clip(o, 1e-4, 1 - 1e-4)

def wm(v): return float(np.average(v, weights=TR.W))

if which == "R9":
    lam = LAMBDA; rows = []
    seeds = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else SEEDS3
    for sd in seeds:
        y = s_TR.astype(int); e, _ = keep_prob(TR, "M1 group (sex, race, year)", sd)
        sh = hide(TR, y, "M1 group (sex, race, year)", sd); sv = hide(VA, s_VA, "M1 group (sex, race, year)", sd + 100)
        # truth (oracle models fitted on the full labels y; out-of-fold)
        Py = cache(f"r9_Py_{sd}", lambda: oof_fit(TR[ABC], y, sd, False, 5))          # P(y=1 | x~, z)
        eta = cache(f"r9_eta_{sd}", lambda: oof_fit(TR[cols], y, sd, False, 5))        # eta(x_D, z)
        h = e * Py                                                                        # true P(s=1 | x~, z)
        gk = group_key(TR, "sex_year")
        c_true = pd.Series(e * y * TR.W.values).groupby(gk.values).sum() / pd.Series(y * TR.W.values).groupby(gk.values).sum()
        c = gk.map(c_true).values                                                         # true labelling frequency per cell
        hh0 = cache(f"r9_helper_{sd}", lambda: helper_oof(TR, sh, ABC, sd))
        hd0 = cache(f"r9_helperD_{sd}", lambda: helper_oof(TR, sh, cols, sd)) if sd == 0 else None
        c0 = np.clip(c_rows(sh, sv), 0.05, 1.0)
        settings = [("Privileged Helper, estimated c", hh0, c0), ("Privileged Helper, c x 0.8", hh0, np.clip(c0 * .8, .05, 1)),
                    ("Privileged Helper, c x 1.2", hh0, np.clip(c0 * 1.2, .05, 1)), ("Deployable-only Helper", hd0, c0),
                    ("Over-confident Helper (T = 2)", sharpen(hh0, 2.0), c0), ("Privileged Helper, true c", hh0, c)]
        if sd != 0: settings = settings[:1]
        for name, hh, cc in settings:
            q = np.clip((1 - cc) / cc * hh / (1 - hh), 0, 1)
            # E[t^ | x~, z] with s ~ Bernoulli(h) (labelled positives floored at 0.5 as in the implementation)
            t1 = np.maximum((1 - lam) * 1 + lam * np.clip(hh / cc, 0, 1), 0.5); t0 = (1 - lam) * q + lam * np.clip(hh / cc, 0, 1)
            m_hat = h * t1 + (1 - h) * t0
            m_true = np.minimum(1, h / c)                                                 # E[t | x~, z] (Theorem 1)
            kap = (1 - lam) * (1 - cc) / (cc * (1 - hh)) + lam / cc
            rho = np.quantile(hh, 0.999); kbar = float(np.max(kap[hh <= rho]))
            dc = np.abs(cc - c) / cc
            helper_pt = 2 * wm((kap * (hh - h)) ** 2); c_pt = 2 * wm((h / c * dc) ** 2)
            helper_wc = 2 * kbar ** 2 * wm((hh - h) ** 2); c_wc = 2 * float(dc.max()) ** 2 * wm(eta ** 2)
            # Final model and tau^ = E[t^ | x_D, z], both cross-fitted (2 folds) on the training years
            t_hat = clip_target(sh, hh, cc)
            key = f"{sd}_{name[:12].replace(' ', '')}_{abs(hash(name)) % 997}"
            f = cache(f"r9_f_{key}", lambda: oof_fit(TR[cols], t_hat, sd + 7, True, 2))
            tau = cache(f"r9_tau_{key}", lambda: oof_fit(TR[cols], m_hat, sd + 11, True, 2))
            beta = np.maximum(h / c - 1, 0)
            r = dict(seed=sd, setting=name, share_hhat_gt_chat=wm(hh > cc), clip_mass_true=wm(beta),
                     target_err_actual=wm((m_hat - m_true) ** 2), target_bound_pointwise=helper_pt + c_pt,
                     target_bound_worstcase=helper_wc + c_wc, kappa_bar=kbar,
                     fit_term=2 * wm((f - tau) ** 2), bias_actual=wm((tau - eta) ** 2),
                     final_err_actual=wm((f - eta) ** 2),
                     final_bound_pointwise=2 * wm((f - tau) ** 2) + 2 * (helper_pt + c_pt),
                     final_bound_thm3=2 * wm((f - tau) ** 2) + 2 * (helper_wc + c_wc),
                     helper_mse=wm((hh - h) ** 2), delta_c=float(dc.max()),
                     auc_true=wauc(y, f, TR.W.values))
            rows.append(r); LOG("R9", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
            pd.DataFrame(rows).to_csv(f"{OUT3}/R9_bound_by_seed_{'_'.join(map(str, seeds))}.csv", index=False)

# ---------------- R10: is labelling SCAR? (recorded prevalence by sex x year, 2016-2022) ----------------
if which == "R10":
    from scipy import stats
    D = pd.concat([TR.assign(s=s_TR), VA.assign(s=s_VA), TE.assign(s=s_TE)], ignore_index=True)
    D["w"] = D.W / D.W.mean()
    yrs = pd.get_dummies(D.YEAR.astype(str), drop_first=True).astype(float); boy = (D.SEX == "Boy").astype(float).values[:, None]
    X_red = np.hstack([yrs.values, boy]); X_full = np.hstack([X_red, yrs.values * boy])
    def llf(X):
        m = LogisticRegression(penalty=None, solver="newton-cholesky", max_iter=200, tol=1e-10).fit(X, D.s, sample_weight=D.w)
        p = m.predict_proba(X)[:, 1]; return float(np.sum(D.w * (D.s * np.log(p) + (1 - D.s) * np.log(1 - p))))
    lr = 2 * (llf(X_full) - llf(X_red)); dfree = yrs.shape[1]
    G = D.groupby(["YEAR", "SEX"]).apply(lambda g: np.average(g.s, weights=g.w)).unstack()
    rows = [dict(test="sex x year interaction (LR)", stat=lr, df=dfree, p=stats.chi2.sf(lr, dfree))]
    rr = (G["Boy"] / G["Girl"]); rows += [dict(test=f"boy/girl ratio {y}", stat=v) for y, v in rr.items()]
    rows += [dict(test=f"rel. prevalence vs 2022 {s} {y}", stat=G.loc[y, s] / G.loc[2022, s]) for s in ("Boy", "Girl") for y in G.index]
    d = pd.DataFrame(rows); d.to_csv(f"{OUT3}/R10_scar_test.csv", index=False); LOG(d.round(4).to_string())
