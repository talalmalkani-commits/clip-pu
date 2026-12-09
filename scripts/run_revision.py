# Revision experiments (R1-R7). Runs locally on the NSCH 2016-2024 files; caches predictions.
import os, sys, json, time, numpy as np, pandas as pd
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nsch_setup.py')).read())
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
import xgboost as xgb
OUT3 = os.path.join(OUT, 'revision'); CACHE = os.path.join(OUT, 'cache')
os.makedirs(OUT3, exist_ok=True); os.makedirs(CACHE, exist_ok=True)
SEEDS3 = [0, 1, 2]; NB = 1000
cols = T["A+B"]
which = sys.argv[1] if len(sys.argv) > 1 else "all"

def cache(key, fn):
    p = f"{CACHE}/{key}.npy"
    if os.path.exists(p): return np.load(p)
    v = fn(); np.save(p, v); return v

def helper(seed, s_tr, tag="real"):
    return cache(f"helper_{tag}_{seed}", lambda: helper_oof(TR, s_tr, HELPER_COLS, seed))

def c_rows(s_tr, s_va, mode="sex_year", M=1.0):
    return estimate_c(TR, s_tr, VA, s_va, mode, M)[0]

# ---------------- PU baselines ----------------
def prior_from_c(s_tr, c):  # class prior pi = P(y=1) implied by labelling frequencies
    return float(np.average(s_tr / c, weights=TR.W.values))

_LP = {}
def lin_X(fit_df):
    if 'pre' not in _LP:
        _LP['pre'] = linear_prep(cols, TR).fit(TR[cols])
    X = _LP['pre'].transform(fit_df[cols]); X = X.toarray() if hasattr(X, "toarray") else X
    return X.astype(np.float32)

def pu_mlp(s_tr, pi, nn=True, seed=0, epochs=20, bs=4096, bsp=1024, lr=1e-3, wd=1e-4, beta=0.0, gamma=1.0):
    """uPU / nnPU (du Plessis et al. 2015; Kiryo et al. 2017) with the logistic loss, 2-layer ReLU MLP (128, 64), Adam.
    P = labelled positives, U = all training children (a sample of the marginal). Logistic loss avoids the vanishing
    gradients of the sigmoid loss at a small class prior. Returns validation+test scores and how often nnPU's correction fired."""
    rng = np.random.default_rng(seed); X = lin_X(TR); Xv = lin_X(VT); d = X.shape[1]
    P = X[s_tr == 1]
    sizes = [d, 128, 64, 1]; Wt = [rng.normal(0, np.sqrt(2 / a), (a, b)).astype(np.float32) for a, b in zip(sizes[:-1], sizes[1:])]
    Bs = [np.zeros(b, np.float32) for b in sizes[1:]]
    mW = [np.zeros_like(w) for w in Wt]; vW = [np.zeros_like(w) for w in Wt]; mB = [np.zeros_like(b) for b in Bs]; vB = [np.zeros_like(b) for b in Bs]
    sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))
    softplus = lambda z: np.logaddexp(0, z)
    def fwd(x):
        h = [x]
        for k in range(3):
            z = h[-1] @ Wt[k] + Bs[k]; h.append(np.maximum(z, 0) if k < 2 else z)
        return h
    def back(h, dz):
        gW, gB = [None] * 3, [None] * 3
        for k in (2, 1, 0):
            gW[k] = h[k].T @ dz; gB[k] = dz.sum(0)
            if k > 0: dz = (dz @ Wt[k].T) * (h[k] > 0)
        return gW, gB
    t = 0; fired = 0
    for ep in range(epochs):
        perm = rng.permutation(len(X))
        for i in range(0, len(X), bs):
            u = X[perm[i:i + bs]]; p = P[rng.integers(0, len(P), bsp)]
            hu, hp = fwd(u), fwd(p); zu, zp = hu[-1], hp[-1]
            su, spp = sig(zu), sig(zp)
            neg = np.mean(softplus(zu)) - pi * np.mean(softplus(zp))   # estimated negative-class risk
            if nn and neg < -beta:   # nnPU: gradient step on -gamma * neg
                fired += 1; dzu = -gamma * su / len(u); dzp = gamma * pi * spp / len(p)
            else:                    # uPU: gradient of pi*E_p[l(z,+1)] + neg
                dzu = su / len(u); dzp = (-pi * (1 - spp) - pi * spp) / len(p)
            gWu, gBu = back(hu, dzu.astype(np.float32)); gWp, gBp = back(hp, dzp.astype(np.float32))
            t += 1
            for k in range(3):
                for prm, g, m_, v_ in ((Wt, gWu[k] + gWp[k] + wd * Wt[k], mW, vW), (Bs, gBu[k] + gBp[k], mB, vB)):
                    m_[k] = 0.9 * m_[k] + 0.1 * g; v_[k] = 0.999 * v_[k] + 0.001 * g * g
                    prm[k] -= lr * (m_[k] / (1 - 0.9 ** t)) / (np.sqrt(v_[k] / (1 - 0.999 ** t)) + 1e-8)
    print(f"  PU-MLP nn={nn}: nnPU correction fired in {fired}/{t} steps", flush=True)
    return sig(fwd(Xv)[-1].ravel())

def elkan_noto(seed, s_tr):
    g = cache(f"erm_{seed}_{int(s_tr.sum())}", lambda: lgb_pred(lgb_fit(TR[cols], s_tr, seed), VT[cols]))
    c = float(np.average(g[:nV][s_VA == 1], weights=VA.W.values[s_VA == 1]))
    return np.clip(g / c, 0, 1), c

ATTR = ["SEX", "RACE4", "POOR", "INS"]
def sar_em(seed, s_tr, s_va, iters=4):
    """SAR-EM (Bekker et al. 2019): propensity e(x_e) depends on attributes (sex, race, poverty, insurance, year)."""
    E = pd.get_dummies(TR[ATTR].astype(str).assign(Y=TR.YEAR.astype(str)), drop_first=False).values.astype(float)
    c0 = c_rows(s_tr, s_va)
    p_s = cache(f"oofAB_{seed}_{int(s_tr.sum())}", lambda: helper_oof(TR, s_tr, cols, seed))
    f = np.clip(p_s / c0, 1e-4, 1 - 1e-4); e = c0.copy()
    for it in range(iters):
        w = np.where(s_tr == 1, 1.0, f * (1 - e) / np.clip(1 - f * e, 1e-6, None))
        m = lgb_fit(TR[cols], np.clip(w, 0, 1), seed + 100 * it, soft=True); f = np.clip(lgb_pred(m, TR[cols]), 1e-4, 1 - 1e-4)
        # propensity: among (soft) positives, P(s=1 | attributes)
        Xe = np.vstack([E[s_tr == 1], E[s_tr == 0]]); ye = np.r_[np.ones((s_tr == 1).sum()), np.zeros((s_tr == 0).sum())]
        we = np.r_[np.ones((s_tr == 1).sum()), w[s_tr == 0]]
        lr_ = LogisticRegression(max_iter=500, C=1.0).fit(Xe, ye, sample_weight=we); e = np.clip(lr_.predict_proba(E)[:, 1], 0.05, 1)
    return lgb_pred(m, VT[cols])

def final_other(learner, target, seed):
    if learner == "LR":  # soft labels via duplication with weights t and 1-t
        X = lin_X(TR); Xv = lin_X(VT)
        Xd = np.vstack([X, X]); yd = np.r_[np.ones(len(X)), np.zeros(len(X))]; wd = np.r_[target, 1 - target]
        m = LogisticRegression(max_iter=300, C=0.5).fit(Xd, yd, sample_weight=wd); return m.predict_proba(Xv)[:, 1]
    if learner == "XGB":
        m = xgb.XGBRegressor(objective="reg:logistic", n_estimators=N_TREES, learning_rate=0.03, max_depth=6, subsample=0.8,
                             colsample_bytree=0.8, tree_method="hist", random_state=seed, n_jobs=-1)
        m.fit(TR[cols], target); return m.predict(VT[cols])

def clip_target(s_tr, p_s, c, lam=LAMBDA):
    q = np.clip((1 - c) / c * p_s / (1 - p_s), 0, 1)
    t = (1 - lam) * (s_tr + (1 - s_tr) * q) + lam * np.clip(p_s / c, 0, 1)
    return np.where(s_tr == 1, np.maximum(t, 0.5 if lam > 0 else 1.0), t)

def clip_fit(seed, s_tr, s_va, tag="real", c_mult=1.0, c_mode="sex_year", helper_p=None):
    p_s = helper(seed, s_tr, tag) if helper_p is None else helper_p
    c = np.clip(c_rows(s_tr, s_va, c_mode) * c_mult, 0.05, 1.0) if c_mode != "none" else np.ones(len(TR))
    t = clip_target(s_tr, p_s, c)
    return lgb_pred(lgb_fit(TR[cols], t, seed, soft=True), VT[cols]), t

# ---------------- metrics ----------------
w_V = VA.W.values
def tpr(y, yhat, w): return np.sum(w[(y == 1) & yhat]) / max(np.sum(w[y == 1]), 1e-12)
def metrics(y, p, thr):
    t_ = np.array([thr[g] for g in sex_TE]) if isinstance(thr, dict) else np.full(len(p), thr)
    yh = p > t_; w = w_TE; r = dict(AUC=wauc(y, p, w), AUPRC=average_precision_score(y, p, sample_weight=w), ECE=wece(y, p, w),
        Brier=float(np.average((p - y) ** 2, weights=w)), TPR=tpr(y, yh, w), FPR=np.sum(w[(y == 0) & yh]) / np.sum(w[y == 0]))
    for g in ("Boy", "Girl"):
        m = sex_TE == g; r[f"TPR_{g}"] = tpr(y[m], yh[m], w[m]); r[f"AUC_{g}"] = wauc(y[m], p[m], w[m])
    r["SexGap"] = abs(r["TPR_Boy"] - r["TPR_Girl"])
    for nm, grp in (("SexRace", TE.SEX + "|" + TE.RACE4), ("SexPov", TE.SEX + "|" + TE.POOR), ("SexIns", TE.SEX + "|" + TE.INS)):
        tp = {g: tpr(y[(grp == g).values], yh[(grp == g).values], w[(grp == g).values]) for g in grp.unique() if ((grp == g) & (y == 1)).sum() >= 30}
        r[f"MaxGap_{nm}"] = max(tp.values()) - min(tp.values()); r[f"MinTPR_{nm}"] = min(tp.values())
    return r

def thresholds(p, s_va, eo=False):
    pv = p[:nV]
    return eo_thresholds(s_va, pv, w_V, sex_VA) if eo else thr_at_spec(s_va, pv, w_V)

# ======================= R1: baselines on real labels =======================
if which in ("all", "R1"):
    rows, preds_all = [], {}
    for sd in SEEDS3:
        t0 = time.time(); P = {}
        P["ERM (LightGBM)"] = cache(f"erm_{sd}_{int(s_TR.sum())}", lambda: lgb_pred(lgb_fit(TR[cols], s_TR, sd), VT[cols]))
        P["Elkan–Noto"], cEN = elkan_noto(sd, s_TR)
        c_sy = c_rows(s_TR, s_VA); pi = prior_from_c(s_TR, c_sy)
        P["uPU (MLP)"] = cache(f"upu2_{sd}", lambda: pu_mlp(s_TR, pi, nn=False, seed=sd))
        P["nnPU (MLP)"] = cache(f"nnpu2_{sd}", lambda: pu_mlp(s_TR, pi, nn=True, seed=sd))
        P["SAR-EM"] = cache(f"saram_{sd}", lambda: sar_em(sd, s_TR, s_VA))
        P["LUPI distillation (raw labels)"] = cache(f"distill_{sd}", lambda: clip_fit(sd, s_TR, s_VA, c_mode="none")[0])
        P["CLiP-PU"] = cache(f"clip_{sd}", lambda: clip_fit(sd, s_TR, s_VA)[0])
        for nm, p in P.items():
            for eo in (False, True):
                thr = thresholds(p, s_VA, eo); r = metrics(s_TE, p[nV:], thr)
                rows.append(dict(seed=sd, method=nm + (" + EO" if eo else ""), **r))
        preds_all[sd] = P
        print("R1 seed", sd, "pi", round(pi, 4), "cEN", round(cEN, 3), round(time.time() - t0, 1), "s", flush=True)
    d = pd.DataFrame(rows); d.to_csv(f"{OUT3}/R1_baselines_by_seed.csv", index=False)
    d.groupby("method").agg(["mean", "std"]).round(4).to_csv(f"{OUT3}/R1_baselines.csv"); print(d.groupby("method")[["AUC", "ECE", "SexGap", "TPR_Girl", "FPR", "MaxGap_SexRace"]].mean().round(4))
    # paired design bootstrap (1000 replicates) CLiP-PU vs each baseline, seed-wise
    B = []
    for sd in SEEDS3:
        P = preds_all[sd]; pt = {k: v[nV:] for k, v in P.items()}; th = {k: thresholds(v, s_VA) for k, v in P.items()}
        b = boot_compare(s_TE, pt, w_TE, sex_TE, th, "CLiP-PU", TE_groups, n=NB, seed=sd, keys=("AUC", "AUC_Girl", "TPRgap_SEX", "TPR_Girl", "FPR"))
        b["seed"] = sd; B.append(b)
    pd.concat(B).to_csv(f"{OUT3}/R1_paired_bootstrap.csv", index=False); print(pd.concat(B).head(12))

# ======================= R2: model-agnostic =======================
if which in ("all", "R2"):
    rows = []
    for sd in SEEDS3:
        p_s = helper(sd, s_TR); t = clip_target(s_TR, p_s, c_rows(s_TR, s_VA))
        for L in ("LR", "XGB"):
            pe = cache(f"erm{L}_{sd}", lambda: final_other(L, s_TR.astype(float), sd))
            pc = cache(f"clip{L}_{sd}", lambda: final_other(L, t, sd))
            for nm, p in ((f"ERM ({L})", pe), (f"CLiP-PU ({L})", pc)):
                rows.append(dict(seed=sd, method=nm, **metrics(s_TE, p[nV:], thresholds(p, s_VA))))
        print("R2 seed", sd, flush=True)
    d = pd.DataFrame(rows); d.to_csv(f"{OUT3}/R2_model_agnostic_by_seed.csv", index=False)
    d.groupby("method").agg(["mean", "std"]).round(4).to_csv(f"{OUT3}/R2_model_agnostic.csv"); print(d.groupby("method")[["AUC", "ECE", "SexGap", "TPR_Girl"]].mean().round(4))

# ======================= R3: misspecified labelling frequency =======================
if which in ("all", "R3"):
    rows = []
    for sd in SEEDS3:
        for k in (0.8, 0.9, 1.0, 1.1, 1.2):
            p = cache(f"clipmult_{sd}_{k}", lambda: clip_fit(sd, s_TR, s_VA, c_mult=k)[0])
            for eo in (False, True):
                rows.append(dict(seed=sd, c_mult=k, thresholds="EO" if eo else "single", **metrics(s_TE, p[nV:], thresholds(p, s_VA, eo))))
        print("R3 seed", sd, flush=True)
    d = pd.DataFrame(rows); d.to_csv(f"{OUT3}/R3_misspec_real_by_seed.csv", index=False)
    d.groupby(["thresholds", "c_mult"]).agg(["mean", "std"]).round(4).to_csv(f"{OUT3}/R3_misspec_real.csv")
    print(d.groupby(["thresholds", "c_mult"])[["AUC", "ECE", "Brier", "SexGap", "TPR_Girl"]].mean().round(4))

# ======================= R4: semi-synthetic mechanisms =======================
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

MECHS = ["M1 group (sex, race, year)", "M2 SES and access", "M3 severity", "M4 instance-dependent"]
if which in ("all", "R4"):
    rows = []
    for mech in MECHS:
        for sd in SEEDS3:
            tag = f"{mech[:2]}_{sd}"
            sh = hide(TR, s_TR, mech, sd); sv = hide(VA, s_VA, mech, sd + 100)
            P = {}
            P["ERM (LightGBM)"] = cache(f"semi_erm_{tag}", lambda: lgb_pred(lgb_fit(TR[cols], sh, sd), VT[cols]))
            g = P["ERM (LightGBM)"]; cEN = float(np.average(g[:nV][sv == 1], weights=w_V[sv == 1])); P["Elkan–Noto"] = np.clip(g / cEN, 0, 1)
            pi = prior_from_c(sh, c_rows(sh, sv))
            P["nnPU (MLP)"] = cache(f"semi_nnpu2_{tag}", lambda: pu_mlp(sh, pi, nn=True, seed=sd))
            P["SAR-EM"] = cache(f"semi_sar_{tag}", lambda: sar_em(sd, sh, sv))
            P["LUPI distillation (raw labels)"] = cache(f"semi_dist_{tag}", lambda: clip_fit(sd, sh, sv, tag=f"semi{tag}", c_mode="none")[0])
            P["CLiP-PU"] = cache(f"semi_clip_{tag}", lambda: clip_fit(sd, sh, sv, tag=f"semi{tag}")[0])
            for nm, p in P.items():
                for eo in (False, True):
                    thr = eo_thresholds(sv, p[:nV], w_V, sex_VA) if eo else thr_at_spec(sv, p[:nV], w_V)
                    rows.append(dict(mechanism=mech, seed=sd, method=nm + (" + EO" if eo else ""), hidden_share=1 - sh.sum() / s_TR.sum(),
                                     **metrics(s_TE, p[nV:], thr)))
            print("R4", mech, sd, flush=True)
            pd.DataFrame(rows).to_csv(f"{OUT3}/R4_mechanisms_by_seed.csv", index=False)
    d = pd.DataFrame(rows)
    d.groupby(["mechanism", "method"]).agg(["mean", "std"]).round(4).to_csv(f"{OUT3}/R4_mechanisms.csv")
    print(d.groupby(["mechanism", "method"])[["AUC", "AUC_Girl", "TPR_Girl", "SexGap", "ECE"]].mean().round(4))

# ======================= R5: formal leakage signature test =======================
if which in ("all", "R5"):
    since = (TE.SC_AGE_YEARS - TE.K2Q35A_1_YEARS).values
    bins = {"0-1 y": (since >= 0) & (since <= 1), "2-3 y": (since >= 2) & (since <= 3), "4-6 y": (since >= 4) & (since <= 6), "7+ y": since >= 7}
    tiers = ["A", "A+Bfunc", "A+B", "A+B+C", "C_only"]
    PT = {t: cache(f"tier_{t}_0", lambda: lgb_pred(lgb_fit(TR[T[t]], s_TR, 0), TE[T[t]])) for t in tiers}
    age = TE.SC_AGE_YEARS.values.astype(int); neg = s_TE == 0
    def bin_auc(p, idx_w, agematch, bmask):
        m = neg | (bmask & (s_TE == 1)); w = idx_w.copy()
        if agematch:  # reweight negatives so their single-year age distribution equals that of the bin's positives
            pa = pd.Series(w[bmask & (s_TE == 1)]).groupby(age[bmask & (s_TE == 1)]).sum(); pa /= pa.sum()
            na = pd.Series(w[neg]).groupby(age[neg]).sum(); na /= na.sum()
            ratio = (pa / na).reindex(range(0, 18)).fillna(0).values; w = np.where(neg, w * ratio[age], w)
        mm = m & (w > 0); return wauc(s_TE[mm], p[mm], w[mm])
    def stats(wv, agematch):
        a = {t: [bin_auc(PT[t], wv, agematch, bins[b]) for b in bins] for t in tiers}
        x = np.array([0.5, 2.5, 5.0, 9.0])
        slope = {t: np.polyfit(x, a[t], 1)[0] for t in tiers}
        return a, slope
    G = TE_groups; rng = np.random.default_rng(0); res = []
    for agematch in (False, True):
        a0, s0 = stats(w_TE, agematch); bs = []
        for b in range(NB):
            idx = strat_sample(G, rng); wb = np.bincount(idx, minlength=len(TE)).astype(float) * w_TE
            bs.append(stats(wb, agematch)[1])
        bs = pd.DataFrame(bs)
        for t in tiers:
            d_ = bs[t] - bs["A+Bfunc"]
            res.append(dict(age_matched=agematch, tier=t, **{f"AUC_{k}": v for k, v in zip(bins, a0[t])}, slope_per_year=s0[t],
                            slope_lo=np.quantile(bs[t], .025), slope_hi=np.quantile(bs[t], .975),
                            diff_vs_Bfunc=s0[t] - s0["A+Bfunc"], diff_lo=np.quantile(d_, .025), diff_hi=np.quantile(d_, .975),
                            p_one_sided=float(np.mean(d_ <= 0)) if t != "A+Bfunc" else np.nan,
                            p_slope_pos=float(np.mean(bs[t] <= 0))))
        print("R5 agematch", agematch, flush=True)
    d = pd.DataFrame(res); d.to_csv(f"{OUT3}/R5_leakage_signature_test.csv", index=False); print(d.round(4).to_string())


# ======================= R7: Helper quality (privileged vs deployable Helper), out-of-fold on training years =======================
if which in ("all", "R7"):
    rows = []; wtr = TR.W.values; c_r = c_rows(s_TR, s_VA)
    for sd in SEEDS3:
        for nm, p in (("Helper A+B+C (privileged)", helper(sd, s_TR)), ("Helper A+B (deployable)", cache(f"oofAB_{sd}_{int(s_TR.sum())}", lambda: helper_oof(TR, s_TR, cols, sd)))):
            pp = np.clip(p, 1e-6, 1 - 1e-6)
            rows.append(dict(seed=sd, helper=nm, AUC=wauc(s_TR, p, wtr), AUPRC=average_precision_score(s_TR, p, sample_weight=wtr),
                             Brier=float(np.average((p - s_TR) ** 2, weights=wtr)), LogLoss=float(-np.average(s_TR * np.log(pp) + (1 - s_TR) * np.log(1 - pp), weights=wtr)),
                             ECE=wece(s_TR, p, wtr),
                             frac_h_gt_c=float(np.average(p > c_r, weights=wtr)), clip_mass=float(np.average(np.clip(p / c_r - 1, 0, None), weights=wtr)),
                             implied_prev_target=float(np.average(np.minimum(1, p / c_r), weights=wtr)), implied_prev_s_over_c=float(np.average(s_TR / c_r, weights=wtr))))
    d = pd.DataFrame(rows); d.to_csv(f"{OUT3}/R7_helper_quality_by_seed.csv", index=False)
    d.groupby("helper").agg(["mean", "std"]).round(5).to_csv(f"{OUT3}/R7_helper_quality.csv"); print(d.groupby("helper").mean().round(5))

# ======================= R6: variable accounting =======================
if which in ("all", "R6"):
    allv = set(raw.columns) - {"REGION", "RACE4", "SEX", "POOR", "INS", "W", "YEAR", "A1_AGE_AT_BIRTH", "A2_AGE_AT_BIRTH"}
    used = set(T["A+B+C"]); lab = set(TARGETS["Autism"]["drop"])
    rest = sorted(allv - used - lab)
    pd.Series(rest).to_csv(f"{OUT3}/R6_excluded_variables.csv", index=False); print(len(allv), len(used), len(lab & allv), len(rest)); print(rest)
print("done", which)
