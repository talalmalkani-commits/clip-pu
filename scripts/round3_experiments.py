# Round-3 revision experiments R11-R20 (CLiP-PU, NSCH 2016-2024).
# Same code as the round-3 cells of notebooks/clip_pu_nsch.ipynb, as one script. Put the NSCH topical Stata files
# in ./nsch_data (or /kaggle/input) and run: python scripts/round3_experiments.py
# Every result table is printed between ### BEGIN / ### END markers and saved under nsch_out/tables/round3/.
import os, io, re, glob, json, time, zipfile, warnings, hashlib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
import lightgbm as lgb, xgboost as xgb
warnings.filterwarnings("ignore")

QUICK = False            # True = fast test (subsample, 1 seed, fewer trees)
SEEDS = [0] if QUICK else [0, 1, 2]
N_BOOT = 50 if QUICK else 200
DATA_DIRS = ["/kaggle/input", "./nsch_data", "/tmp/nsch_raw"]
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "./nsch_out"
RUNS, FIGS, TABS = f"{OUT}/runs", f"{OUT}/figures", f"{OUT}/tables"
for d in (RUNS, FIGS, TABS): os.makedirs(d, exist_ok=True)

TRAIN_YEARS, VAL_YEAR, TEST_YEARS = list(range(2016, 2022)), 2022, [2023, 2024]
REF_YEAR = VAL_YEAR      # reference year for labelling frequency (never a test year)
M_DEFAULT = 1.0          # saturation multiplier: true prevalence = M * reference-year prevalence
LAMBDA = 0.5             # weight of Helper distillation in the soft target
AGE_MIN = 3
RUN = dict(E0=True, E1=True, E2=True, E3=True, E4=True, E5=True, E6=True, E7=True, E8=True,
           E9=True, E10=True, E11=True, E12=True)
# v2: ONLY_NEW = True runs only E0 + the new v2 experiments E9-E12 (about 1-1.5 h). Use False for the full paper run.
ONLY_NEW = True     # True = run ONLY the new v2 parts (E0, E9-E12). Old E1-E8 results are already done.
if ONLY_NEW:
    RUN.update(E1=False, E2=False, E3=False, E4=False, E5=False, E6=False, E7=False, E8=False)
# v3 major revision: reviewer experiments R1-R7
RUN_REV = dict(R1=True, R2=True, R3=True, R4=True, R5=True, R6=True, R7=True)
ONLY_REVISION = True  # True = skip E9-E12 too (already done)
if ONLY_REVISION:
    RUN.update(E9=False, E10=False, E11=False, E12=False)
print("OUT =", OUT, "| QUICK =", QUICK)
# v4 (round-3 reviewer comments): R1-R7 are done; run only the new experiments R11-R20 (about 6-9 h on CPU)
RUN.update(E0=False)
RUN_REV = {k: False for k in RUN_REV}
RUN3 = dict(R11=True, R13=True, R12=True, R14=True, R15=True, R16=True, R18=True, R19=True, R20=True,
            R17_T21=True, R17_T20=True, R17_T22=True, R17_T26=True, R17_T18=True, R17_T6=True)
SEEDS10 = list(range(10))


def find_year_files():
    found = {}
    for base in DATA_DIRS:
        if not os.path.isdir(base): continue
        for p in glob.glob(f"{base}/**/*", recursive=True):
            m = re.search(r"nsch_(20\d\d)e?_topical\.dta$", os.path.basename(p), re.I)
            if m: found.setdefault(int(m.group(1)), ("dta", p))
            elif p.lower().endswith(".zip"):
                try:
                    with zipfile.ZipFile(p) as z:
                        for n in z.namelist():
                            m = re.search(r"nsch_(20\d\d)e?_topical\.dta$", os.path.basename(n), re.I)
                            if m: found.setdefault(int(m.group(1)), ("zip", p, n))
                except zipfile.BadZipFile:
                    pass
    return dict(sorted(found.items()))

def read_year(spec):
    if spec[0] == "dta":
        d = pd.read_stata(spec[1], convert_categoricals=False)
    else:
        with zipfile.ZipFile(spec[1]) as z:
            d = pd.read_stata(io.BytesIO(z.read(spec[2])), convert_categoricals=False)
    d.columns = [c.upper() for c in d.columns]
    return d

files = find_year_files()
print("Found years:", list(files))
assert len(files) >= 3, "Attach the NSCH zip files as a Kaggle dataset"
frames = {y: read_year(s) for y, s in files.items()}
common = sorted(set.intersection(*[set(f.columns) for f in frames.values()]))
raw = pd.concat([f[common].assign(YEAR=y) for y, f in frames.items()], ignore_index=True)
del frames
for c in raw.columns:
    raw[c] = pd.to_numeric(raw[c], errors="coerce")
raw = raw[(raw.SC_AGE_YEARS >= AGE_MIN) & raw.K2Q35A.isin([1, 2])].reset_index(drop=True)
print("Rows (age 3-17, valid autism answer):", len(raw), "| common columns:", len(common))

# derived variables
NE = {9, 23, 25, 33, 44, 50, 34, 36, 42}
MW = {17, 18, 26, 39, 55, 19, 20, 27, 29, 31, 38, 46}
WE = {4, 8, 16, 30, 32, 35, 49, 56, 2, 6, 15, 41, 53}
raw["REGION"] = raw.FIPSST.map(lambda f: "Northeast" if f in NE else "Midwest" if f in MW else "West" if f in WE else "South")
raw["RACE4"] = np.where(raw.SC_HISPANIC_R == 1, "Hispanic",
               np.where(raw.SC_RACE_R == 1, "White", np.where(raw.SC_RACE_R == 2, "Black", "Other")))
raw["SEX"] = np.where(raw.SC_SEX == 2, "Girl", "Boy")
raw["POOR"] = np.where(raw.FPL_I1 < 100, "Below poverty", "Above poverty")
raw["INS"] = raw.INSTYPE.map({1: "Public", 2: "Private", 3: "Public+Private", 5: "Uninsured"}).fillna("Unknown")
raw["A1_AGE_AT_BIRTH"] = raw.A1_AGE - raw.SC_AGE_YEARS
raw["A2_AGE_AT_BIRTH"] = raw.A2_AGE - raw.SC_AGE_YEARS
raw["W"] = raw.FWC / raw.groupby("YEAR").FWC.transform("mean")   # survey weight, normalised per year
if QUICK:
    raw = pd.concat([d.sample(min(len(d), 12000), random_state=0) for _, d in raw.groupby("YEAR")]).reset_index(drop=True)
    print("QUICK subsample:", len(raw))

TIER_A = ["SC_SEX", "SC_AGE_YEARS", "SC_RACE_R", "SC_HISPANIC_R", "BIRTHWT", "BIRTHWT_L", "BIRTHWT_VL", "BIRTHWT_OZ_S",
          "K2Q05", "BORNUSA", "K6Q40", "AGEPOS4", "A1_AGE_AT_BIRTH", "A2_AGE_AT_BIRTH", "A1_BORN", "A2_BORN",
          "A1_GRADE", "A2_GRADE", "A1_SEX", "A2_SEX", "A1_RELATION", "A1_MARITAL", "HIGRADE", "HOUSE_GEN", "HHLANGUAGE",
          "TOTKIDS_R", "TOTMALE", "TOTFEMALE", "TOTAGE_0_5", "TOTAGE_6_11", "TOTAGE_12_17", "FAMCOUNT", "HHCOUNT",
          "METRO_YN", "FPL_I1", "FOODSIT", "K11Q61", "K11Q62", "S9Q34", "ACE1", "ACE3", "ACE4", "ACE5", "ACE6", "ACE7",
          "ACE8", "ACE9", "ACE10", "K9Q40", "K9Q41", "K11Q43R", "K10Q11", "K10Q12", "K10Q13", "K10Q14", "K10Q20",
          "K10Q22", "K10Q23", "K10Q30", "K10Q31", "K10Q40_R"]
TIER_B = ["K2Q30A", "K2Q31A", "K2Q32A", "K2Q33A", "K2Q34A", "K2Q36A", "K2Q37A", "K2Q38A", "K2Q40A", "K2Q42A", "K2Q43B",
          "K2Q60A", "K2Q61A", "DOWNSYN", "ALLERGIES", "HEADACHE", "HEART", "BLOOD", "CYSTFIB", "BLINDNESS", "K2Q01",
          "K2Q01_D", "BMICLASS", "HEIGHT", "WEIGHT", "BREATHING", "STOMACH", "SWALLOWING", "PHYSICALPAIN", "HANDS",
          "COORDINATION", "TOOTHACHES", "GUMBLEED", "CAVITIES", "MAKEFRIEND", "MEMORYCOND", "DRESSING", "ERRANDALONE",
          "WALKSTAIRS", "HOURSLEEP", "HOURSLEEP05", "BEDTIME", "PHYSACTIV", "K6Q70_R", "K6Q71_R", "K6Q72_R", "K6Q73_R",
          "K7Q70_R", "K7Q82_R", "K7Q83_R", "K7Q84_R", "K7Q85_R", "DISTRACTED", "PLAYWELL", "HURTSAD", "CLEAREXP",
          "RECOGABC", "RECOGBEGIN", "WRITENAME", "REPEATED", "K7Q02R_R", "K7Q04R_R", "K7Q30", "K7Q31", "K7Q32",
          "K7Q33", "K7Q37", "K7Q38", "STARTSCHOOL", "K6Q60_R", "K6Q61_R", "K8Q11", "K8Q21", "K8Q30", "K8Q35", "K9Q96",
          "HOPEFUL", "STRENGTHS", "TALKABOUT", "WKTOSOLVE", "A1_MENTHEALTH", "A1_PHYSHEALTH", "A2_MENTHEALTH",
          "A2_PHYSHEALTH", "WGTCONC", "K10Q41_R"]
TIER_C = ["SC_CSHCN", "SC_K2Q10", "SC_K2Q11", "SC_K2Q12", "SC_K2Q13", "SC_K2Q14", "SC_K2Q15", "SC_K2Q16", "SC_K2Q17",
          "SC_K2Q18", "SC_K2Q19", "SC_K2Q20", "SC_K2Q21", "SC_K2Q22", "SC_K2Q23", "TOTCSHCN", "TOTNONSHCN", "K4Q36",
          "K4Q37", "K4Q38", "SPCSERVMO", "K6Q15", "SESCURRSVC", "SESPLANMO", "SESPLANYR", "K4Q22_R", "K4Q23",
          "TREATNEED", "K4Q24_R", "K4Q26", "K5Q10", "K5Q11", "K5Q20_R", "K5Q21", "K5Q22", "K5Q30", "K5Q31_R", "K5Q32",
          "HCABILITY", "HCEXTENT", "HOWMUCH", "ARRANGEHC", "ATHOMEHC", "CUTHOURS", "STOPWORK", "AVOIDCHG", "K6Q27",
          "C4Q04", "K8Q31", "K8Q32", "K8Q34", "WRITEPLAN", "RECEIVECOPY", "BESTFORCHILD", "DISCUSSOPT", "RAISECONC",
          "GAINSKILLS", "POSCHOICE", "CHANGEAGE", "TREATADULT", "TREATCHILD", "HEALTHKNOW", "KEEPINSADULT", "DOCPRIVATE",
          "K6Q10", "K6Q12", "K6Q13A", "K6Q13B", "K6Q14A", "K6Q14B", "INSTYPE", "CURRINS", "K12Q12", "K4Q27",
          "K4Q28X04", "K11Q60", "ADDTREAT", "K2Q31D", "AUTISMMED", "AUTISMTREAT"]

# Tier B items that are themselves clinical diagnoses (often made together with autism) -> sub-tier test "A+Bfunc"
B_DIAG = ["K2Q30A", "K2Q31A", "K2Q32A", "K2Q33A", "K2Q34A", "K2Q36A", "K2Q37A", "K2Q38A", "K2Q60A", "K2Q35A"]

# label-defined variables per target (removed from all tiers)
TARGETS = {
    "Autism":  dict(label="K2Q35A", drop=["K2Q35A", "K2Q35B", "K2Q35C", "K2Q35D", "K2Q35A_1_YEARS", "AUTISMMED", "AUTISMTREAT"]),
    "ADHD":    dict(label="K2Q31A", drop=["K2Q31A", "K2Q31B", "K2Q31C", "K2Q31D", "ADDTREAT"]),
    "Anxiety": dict(label="K2Q33A", drop=["K2Q33A", "K2Q33B", "K2Q33C"]),
}

def tiers_for(target):
    drop = set(TARGETS[target]["drop"])
    a = [v for v in TIER_A if v in raw.columns and v not in drop]
    b = [v for v in TIER_B if v in raw.columns and v not in drop]
    if target != "Autism": b = b + ["K2Q35A"]
    c = [v for v in TIER_C if v in raw.columns and v not in drop]
    bf = [v for v in b if v not in B_DIAG]   # B without clinician-diagnosed conditions (parent-observed functioning only)
    return {"A": a, "A+Bfunc": a + bf, "A+B": a + b, "A+B+C": a + b + c, "C_only": c}

T = tiers_for("Autism")
print({k: len(v) for k, v in T.items()})
pd.DataFrame([(v, t) for t, vs in [("A", TIER_A), ("B", TIER_B), ("C", TIER_C)] for v in vs],
             columns=["variable", "tier"]).to_csv(f"{TABS}/feature_tiers.csv", index=False)

def make_label(df, target="Autism", version="L1"):
    if target != "Autism":
        return (df[TARGETS[target]["label"]] == 1).astype(int).values
    if version == "L1": return (df.K2Q35A == 1).astype(int).values                       # ever told
    if version == "L2": return ((df.K2Q35A == 1) & (df.K2Q35B == 1)).astype(int).values  # currently has
    if version == "L3": return ((df.K2Q35A == 1) & (df.K2Q35B == 1) & df.K2Q35C.isin([2, 3])).astype(int).values

def valid_rows(df, target):
    return df[TARGETS[target]["label"]].isin([1, 2]).values

def wauc(y, p, w):
    if len(np.unique(y)) < 2: return np.nan
    return roc_auc_score(y, p, sample_weight=w)

def sens_at_spec(y, p, w, spec=0.90, thr=None):
    if thr is None:
        neg = p[y == 0]; wn = w[y == 0]; o = np.argsort(neg); cw = np.cumsum(wn[o]) / wn.sum()
        thr = neg[o][np.searchsorted(cw, spec)]
    return np.sum(w[(y == 1) & (p > thr)]) / max(np.sum(w[y == 1]), 1e-9), thr

def wece(y, p, w, bins=15):
    e = np.clip(np.digitize(p, np.linspace(0, 1, bins + 1)[1:-1]), 0, bins - 1); out = 0
    for b in range(bins):
        m = e == b
        if m.any(): out += w[m].sum() / w.sum() * abs(np.average(y[m], weights=w[m]) - np.average(p[m], weights=w[m]))
    return out

def evaluate(y, p, w, df, thr=None):
    r = dict(AUC=wauc(y, p, w), AUPRC=average_precision_score(y, p, sample_weight=w), ECE=wece(y, p, w))
    r["Sens@90Spec"], thr = sens_at_spec(y, p, w, thr=thr)
    for col in ["SEX", "RACE4", "POOR", "INS"]:
        aucs, tprs = {}, {}
        for g in df[col].unique():
            m = (df[col] == g).values
            if (y[m] == 1).sum() >= 20:
                aucs[g] = wauc(y[m], p[m], w[m]); tprs[g] = sens_at_spec(y[m], p[m], w[m], thr=thr)[0]
                r[f"AUC_{col}_{g}"] = aucs[g]; r[f"TPR_{col}_{g}"] = tprs[g]
        if len(aucs) > 1:
            r[f"AUCgap_{col}"] = max(aucs.values()) - min(aucs.values())
            r[f"TPRgap_{col}"] = max(tprs.values()) - min(tprs.values())
    return r

def boot_diff(y, p1, p2, w, n=N_BOOT, seed=0):
    rng = np.random.default_rng(seed); d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0: continue
        d.append(wauc(y[i], p1[i], w[i]) - wauc(y[i], p2[i], w[i]))
    d = np.array(d); return d.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5), np.mean(d <= 0)

def boot_ci(y, p, w, n=N_BOOT, seed=0):
    rng = np.random.default_rng(seed); a = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum(): a.append(wauc(y[i], p[i], w[i]))
    return np.percentile(a, 2.5), np.percentile(a, 97.5)

N_TREES = 150 if QUICK else 600
LGB_P = dict(n_estimators=N_TREES, learning_rate=0.03, num_leaves=31, min_child_samples=50, subsample=0.8,
             subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, n_jobs=-1)

def lgb_fit(X, y, seed, soft=False, sample_weight=None):
    p = dict(LGB_P, random_state=seed)
    if soft:
        m = lgb.LGBMRegressor(objective="cross_entropy", **p); m.fit(X, y, sample_weight=sample_weight); return m
    m = lgb.LGBMClassifier(**p); m.fit(X, y, sample_weight=sample_weight); return m

def lgb_pred(m, X):
    return m.predict(X) if isinstance(m, lgb.LGBMRegressor) else m.predict_proba(X)[:, 1]

def linear_prep(cols, df):
    cat = [c for c in cols if df[c].nunique() <= 12]; num = [c for c in cols if c not in cat]
    return ColumnTransformer([
        ("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value=-1),
                              OneHotEncoder(handle_unknown="ignore", min_frequency=20)), cat),
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), num)])

def fit_predict_baseline(name, cols, tr, te, ytr, seed):
    Xtr, Xte = tr[cols], te[cols]
    if name == "LightGBM":
        m = lgb_fit(Xtr, ytr, seed); return lgb_pred(m, Xte), m
    if name == "XGBoost":
        m = xgb.XGBClassifier(n_estimators=N_TREES, learning_rate=0.03, max_depth=6, subsample=0.8, colsample_bytree=0.8,
                              tree_method="hist", random_state=seed, n_jobs=-1, eval_metric="logloss")
        m.fit(Xtr, ytr); return m.predict_proba(Xte)[:, 1], m
    if name == "CatBoost":
        from catboost import CatBoostClassifier
        m = CatBoostClassifier(iterations=N_TREES, learning_rate=0.05, depth=6, random_seed=seed, verbose=0, thread_count=-1)
        m.fit(Xtr.fillna(-999), ytr); return m.predict_proba(Xte.fillna(-999))[:, 1], m
    if name == "RandomForest":
        m = RandomForestClassifier(n_estimators=100 if QUICK else 300, min_samples_leaf=20, n_jobs=-1, random_state=seed,
                                   max_features="sqrt")
        m.fit(Xtr.fillna(-999), ytr); return m.predict_proba(Xte.fillna(-999))[:, 1], m
    if name == "LogReg":
        m = make_pipeline(linear_prep(cols, tr), LogisticRegression(max_iter=300, C=0.5))
        m.fit(Xtr, ytr); return m.predict_proba(Xte)[:, 1], m
    if name == "MLP":
        m = make_pipeline(linear_prep(cols, tr), MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-3, batch_size=1024,
                          max_iter=15 if QUICK else 40, early_stopping=True, random_state=seed))
        m.fit(Xtr, ytr); return m.predict_proba(Xte)[:, 1], m
    raise ValueError(name)

BASELINES = ["LogReg", "RandomForest", "XGBoost", "LightGBM", "CatBoost", "MLP"]

def group_key(df, mode="sex_year"):
    if mode == "global": return pd.Series("all", index=df.index)
    if mode == "sex_year": return df.SEX + "_" + df.YEAR.astype(str)
    if mode == "sex_race_year": return df.SEX + "_" + df.RACE4 + "_" + df.YEAR.astype(str)
    if mode == "global_year": return "all_" + df.YEAR.astype(str)

def estimate_c(tr, s_tr, ref, s_ref, mode="sex_year", M=M_DEFAULT):
    """c_{g,t} = prev(g,t) / (M * prev(g, reference year)). Returns per-row c for training rows."""
    gk = group_key(tr, mode)
    ref_key = group_key(ref, mode).str.replace(r"_\d{4}$", "", regex=True) if mode != "global" else pd.Series("all", index=ref.index)
    ref_prev = pd.Series(s_ref * ref.W.values, index=ref.index).groupby(ref_key).sum() / ref.W.groupby(ref_key).sum()
    obs = pd.Series(s_tr * tr.W.values, index=tr.index).groupby(gk).sum() / tr.W.groupby(gk).sum()
    base = gk.str.replace(r"_\d{4}$", "", regex=True) if mode != "global" else gk
    if mode == "global":  # single c for all training data relative to reference
        c = (np.average(s_tr, weights=tr.W) / (M * np.average(s_ref, weights=ref.W)))
        return np.full(len(tr), np.clip(c, 0.05, 1.0)), {"all": float(c)}
    c_g = {g: float(np.clip(obs[g] / (M * ref_prev.get(g.rsplit("_", 1)[0] if mode != "global_year" else "all", np.nan)), 0.05, 1.0))
           for g in obs.index}
    return gk.map(c_g).values, c_g

def helper_oof(tr, s_tr, cols, seed, k=5):
    """Out-of-fold Helper predictions p_s on training rows (privileged features)."""
    oof = np.zeros(len(tr))
    for f, (a, b) in enumerate(StratifiedKFold(k, shuffle=True, random_state=seed).split(tr, s_tr)):
        m = lgb_fit(tr.iloc[a][cols], s_tr[a], seed + f); oof[b] = lgb_pred(m, tr.iloc[b][cols])
    return np.clip(oof, 1e-4, 1 - 1e-4)

def clip_pu(tr, s_tr, ref, s_ref, te, final_cols, helper_cols, seed, lam=LAMBDA, c_mode="sex_year", M=M_DEFAULT,
            c_override=None, p_s=None, return_parts=False):
    if p_s is None: p_s = helper_oof(tr, s_tr, helper_cols, seed)
    if c_override is not None: c = c_override; c_g = None
    elif c_mode == "none": c = np.ones(len(tr)); c_g = None
    else: c, c_g = estimate_c(tr, s_tr, ref, s_ref, c_mode, M)
    q = np.clip((1 - c) / c * p_s / (1 - p_s), 0, 1)
    t = (1 - lam) * (s_tr + (1 - s_tr) * q) + lam * np.clip(p_s / c, 0, 1)
    # Eq. (6) exactly as published (round 3: the extra 0.5 floor for labelled positives was removed)
    m = lgb_fit(tr[final_cols], t, seed, soft=True)
    p = lgb_pred(m, te[final_cols])
    return (p, m, dict(c_g=c_g, p_s=p_s, t=t)) if return_parts else (p, m)

def cached(key, fn):
    path = f"{RUNS}/{hashlib.md5(key.encode()).hexdigest()[:16]}.npz"
    if os.path.exists(path): return np.load(path)["p"]
    p = fn(); np.savez_compressed(path, p=p, key=key); return p

tr_mask = raw.YEAR.isin(TRAIN_YEARS).values; va_mask = (raw.YEAR == VAL_YEAR).values; te_mask = raw.YEAR.isin(TEST_YEARS).values
TR, VA, TE = raw[tr_mask].reset_index(drop=True), raw[va_mask].reset_index(drop=True), raw[te_mask].reset_index(drop=True)
s_TR, s_VA, s_TE = make_label(TR), make_label(VA), make_label(TE)
w_TE = TE.W.values
print(f"train {len(TR)} ({s_TR.sum()} autism) | val {len(VA)} ({s_VA.sum()}) | test {len(TE)} ({s_TE.sum()})")
RESULTS = []
def log(exp, **kw):
    RESULTS.append(dict(exp=exp, **kw)); pd.DataFrame(RESULTS).to_csv(f"{TABS}/all_results_long.csv", index=False)

HELPER_COLS = T["A+B+C"]
def run_method(method, tier, seed, tr=None, s_tr=None, te=None, ref=None, s_ref=None, tag="main", **kw):
    tr = TR if tr is None else tr; s_tr = s_TR if s_tr is None else s_tr; te = TE if te is None else te
    ref = VA if ref is None else ref; s_ref = s_VA if s_ref is None else s_ref
    cols = T[tier] if isinstance(tier, str) else tier
    key = f"{tag}|{method}|{tier}|{seed}|{QUICK}|{sorted(kw.items())}"
    def fn():
        if method in BASELINES: return fit_predict_baseline(method, cols, tr, te, s_tr, seed)[0]
        hc = kw.get("helper_cols", HELPER_COLS)
        ps = cached(f"helper|{seed}|{QUICK}|{len(hc)}|{len(tr)}|{int(s_tr.sum())}", lambda: helper_oof(tr, s_tr, hc, seed))
        if method == "Distill-only":   # Helper knowledge, no PU correction
            return clip_pu(tr, s_tr, ref, s_ref, te, cols, hc, seed, lam=1.0, c_mode="none", p_s=ps)[0]
        if method == "PU-global":      # PU correction with one global c, no Helper privilege
            ps2 = cached(f"helperAB|{seed}|{QUICK}|{len(cols)}|{len(tr)}|{int(s_tr.sum())}", lambda: helper_oof(tr, s_tr, cols, seed))
            return clip_pu(tr, s_tr, ref, s_ref, te, cols, cols, seed, lam=0.0, c_mode="global", p_s=ps2)[0]
        if method == "PU-group":       # group/year PU, no Helper privilege
            ps2 = cached(f"helperAB|{seed}|{QUICK}|{len(cols)}|{len(tr)}|{int(s_tr.sum())}", lambda: helper_oof(tr, s_tr, cols, seed))
            return clip_pu(tr, s_tr, ref, s_ref, te, cols, cols, seed, lam=0.0, c_mode="sex_year", p_s=ps2)[0]
        if method == "CLiP-PU":
            return clip_pu(tr, s_tr, ref, s_ref, te, cols, hc, seed, lam=kw.get("lam", LAMBDA),
                           c_mode=kw.get("c_mode", "sex_year"), M=kw.get("M", M_DEFAULT),
                           c_override=kw.get("c_override"), p_s=ps)[0]
        raise ValueError(method)
    return cached(key, fn)

MAIN_METHODS = BASELINES + ["Distill-only", "PU-global", "PU-group", "CLiP-PU"]
if QUICK: MAIN_METHODS = ["LogReg", "LightGBM", "Distill-only", "PU-global", "PU-group", "CLiP-PU"]


def hide_positives(df, y, seed, base={"Boy": 0.85, "Girl": 0.5}, race_mult={"Black": 0.8, "Hispanic": 0.8}):
    rng = np.random.default_rng(seed)
    c = df.SEX.map(base).values * df.RACE4.map(race_mult).fillna(1.0).values * (0.7 + 0.3 * (df.YEAR.values - 2016) / 5)
    c = np.clip(c, 0.05, 1); keep = rng.random(len(y)) < c
    return np.where((y == 1) & keep, 1, 0), c


def strata_groups(df):
    codes = (df.FIPSST.fillna(0) * 100 + df.STRATUM.fillna(0)).astype(int).values
    return [np.where(codes == c)[0] for c in np.unique(codes)]

def strat_sample(groups, rng):
    return np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])

def wquantile(x, w, q):
    o = np.argsort(x); cw = np.cumsum(w[o]) / w[o].sum()
    return x[o][min(np.searchsorted(cw, q), len(x) - 1)]

def thr_at_spec(y, p, w, spec=0.90):
    return wquantile(p[y == 0], w[y == 0], spec)

def eo_thresholds(y, p, w, sex, spec=0.90):
    """Equal-opportunity post-processing (Hardt et al. 2016): one global threshold at 90% specificity on validation,
    then a per-sex threshold so that each sex reaches the same validation TPR."""
    t0 = thr_at_spec(y, p, w, spec)
    target = np.sum(w[(y == 1) & (p > t0)]) / np.sum(w[y == 1])
    return {g: wquantile(p[(y == 1) & (sex == g)], w[(y == 1) & (sex == g)], 1 - target) for g in np.unique(sex)}

def at_threshold(y, p, w, sex, thr):
    """thr: float (single threshold) or dict sex->threshold."""
    t = np.array([thr[g] for g in sex]) if isinstance(thr, dict) else np.full(len(p), thr)
    yhat = p > t; r = {}
    r["TPR"] = np.sum(w[yhat & (y == 1)]) / np.sum(w[y == 1])
    r["FPR"] = np.sum(w[yhat & (y == 0)]) / np.sum(w[y == 0])
    r["PPV"] = np.sum(w[yhat & (y == 1)]) / max(np.sum(w[yhat]), 1e-9)
    for g in ["Boy", "Girl"]:
        m = (sex == g) & (y == 1); r[f"TPR_{g}"] = np.sum(w[m & yhat]) / np.sum(w[m])
    r["TPRgap_SEX"] = abs(r["TPR_Boy"] - r["TPR_Girl"])
    return r

def full_metrics(y, p, w, sex, thr):
    r = dict(AUC=wauc(y, p, w), AUC_Girl=wauc(y[sex == "Girl"], p[sex == "Girl"], w[sex == "Girl"]),
             AUC_Boy=wauc(y[sex == "Boy"], p[sex == "Boy"], w[sex == "Boy"]))
    r.update(at_threshold(y, p, w, sex, thr)); return r

def boot_compare(y, preds, w, sex, thrs, ref, groups, n=N_BOOT, seed=0, keys=("AUC", "AUC_Girl", "TPRgap_SEX", "TPR_Girl", "FPR")):
    """Stratified bootstrap of differences (method - ref) for each method in preds."""
    rng = np.random.default_rng(seed); out = {m: {k: [] for k in keys} for m in preds if m != ref}
    for _ in range(n):
        i = strat_sample(groups, rng)
        base = full_metrics(y[i], preds[ref][i], w[i], sex[i], thrs[ref])
        for m in out:
            r = full_metrics(y[i], preds[m][i], w[i], sex[i], thrs[m])
            for k in keys: out[m][k].append(r[k] - base[k])
    rows = []
    for m, d in out.items():
        for k, v in d.items():
            v = np.array(v); rows.append(dict(method=m, vs=ref, metric=k, diff=v.mean(), lo=np.percentile(v, 2.5),
                                              hi=np.percentile(v, 97.5), p_le0=np.mean(v <= 0)))
    return pd.DataFrame(rows)

TE_groups = strata_groups(TE)
VT = pd.concat([VA, TE], ignore_index=True); nV = len(VA)
sex_VA, sex_TE = VA.SEX.values, TE.SEX.values

# v3 revision setup (shared by R1-R7)
OUT3 = f"{TABS}/revision"; CACHE = f"{RUNS}/rev"
os.makedirs(OUT3, exist_ok=True); os.makedirs(CACHE, exist_ok=True)
SEEDS3 = SEEDS; NB = 100 if QUICK else 1000
cols = T["A+B"]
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
    return t   # Eq. (6) exactly as published (no floor for labelled positives)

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


# Round-3 reviewer experiments R11-R20. Every result table is printed between "### BEGIN <name>" and "### END <name>"
# so the numbers can be read from the log even if output files cannot be downloaded.
from scipy import stats
from sklearn.model_selection import KFold
OUT5 = f"{TABS}/round3"; os.makedirs(OUT5, exist_ok=True)
T0 = time.time()
def stamp(msg): print(f"[{(time.time() - T0) / 60:6.1f} min] {msg}", flush=True)
def show(name, df, floatfmt=6):
    df = df.copy(); df.to_csv(f"{OUT5}/{name}.csv", index=False)
    print(f"### BEGIN {name}"); print(df.round(floatfmt).to_csv(index=False), end=""); print(f"### END {name}", flush=True)

def sharpen(p, T_):
    z = np.log(p / (1 - p)); return np.clip(1 / (1 + np.exp(-T_ * z)), 1e-4, 1 - 1e-4)

def soft_target(s_tr, p_s, c, lam=LAMBDA):
    """Eq. (6) exactly as published: t = (1-lam)[s + (1-s) q] + lam min(1, h/c). No extra floor for labelled positives."""
    q = np.clip((1 - c) / c * p_s / (1 - p_s), 0, 1)
    return (1 - lam) * (s_tr + (1 - s_tr) * q) + lam * np.clip(p_s / c, 0, 1)

# ---- fast weighted AUC for bootstraps (scores fixed, weights change) ----
class FastAUC:
    def __init__(self, p):
        self.o = np.argsort(p, kind="mergesort"); ps = p[self.o]
        self.g = np.r_[0, np.cumsum(ps[1:] != ps[:-1])]; self.G = self.g[-1] + 1
    def __call__(self, y, w):
        yo, wo = y[self.o], w[self.o]
        wp = np.bincount(self.g, wo * (yo == 1), self.G); wn = np.bincount(self.g, wo * (yo == 0), self.G)
        below = np.cumsum(wn) - wn; den = wp.sum() * wn.sum()
        return float(np.sum(wp * (below + 0.5 * wn)) / den) if den > 0 else np.nan

def wtpr(y, yh, w): return np.sum(w[(y == 1) & yh]) / max(np.sum(w[y == 1]), 1e-12)

def general_clip(tr, s_tr, va, s_va, seed, cols_f, helper_p=None, c=None, lam=LAMBDA, c_mode="sex_year", weight=None, out_df=None):
    """CLiP-PU on an arbitrary training frame. Returns predictions on out_df (default VT), targets, helper, c."""
    if helper_p is None: helper_p = helper_oof(tr, s_tr, HELPER_COLS, seed)
    if c is None: c = np.ones(len(tr)) if c_mode == "none" else estimate_c(tr, s_tr, va, s_va, c_mode, 1.0)[0]
    c = np.clip(c, 0.05, 1.0); t = soft_target(s_tr, helper_p, c, lam)
    m = lgb_fit(tr[cols_f], t, seed, soft=True, sample_weight=weight)
    return lgb_pred(m, (VT if out_df is None else out_df)[cols_f]), t, helper_p, c

def eval_vt(p, s_va, y_te=None, eo=False):
    y_te = s_TE if y_te is None else y_te
    return metrics(y_te, p[nV:], thresholds(p, s_va, eo))

stamp("round-3 utilities ready")


# The earlier code floored the target of labelled positives at 0.5 (lam > 0). At lam = 0.5 the floor never binds,
# because then t = 0.5 + 0.5 min(1, h/c) >= 0.5 for s = 1. It binds only for lam > 0.5. Here every lambda is rerun
# with Eq. (6) exactly as published (no floor), and we report how often the old floor would have changed a target.
if RUN3["R11"]:
    rows = []
    for sd in SEEDS3:
        h = helper(sd, s_TR); c = np.clip(c_rows(s_TR, s_VA), 0.05, 1.0)
        for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
            t = soft_target(s_TR, h, c, lam)
            floor_binds = float(np.mean(t[s_TR == 1] < (0.5 if lam > 0 else 1.0)))
            p = cache(f"r11_lam{lam}_{sd}", lambda: lgb_pred(lgb_fit(TR[cols], t, sd, soft=True), VT[cols]))
            for eo in (False, True):
                r = eval_vt(p, s_VA, eo=eo)
                rows.append(dict(seed=sd, lam=lam, thresholds="EO" if eo else "single", share_pos_floor_would_bind=floor_binds,
                                 mean_target_pos=float(np.mean(t[s_TR == 1])),
                                 **{k: r[k] for k in ("AUC", "AUPRC", "ECE", "Brier", "TPR", "TPR_Girl", "SexGap", "FPR")}))
        # pure raw-label distillation of Corollary 1(a): c = 1, lam = 1, target = h
        p = cache(f"r11_distill_pure_{sd}", lambda: lgb_pred(lgb_fit(TR[cols], h, sd, soft=True), VT[cols]))
        for eo in (False, True):
            r = eval_vt(p, s_VA, eo=eo)
            rows.append(dict(seed=sd, lam="distill c=1 (target = h)", thresholds="EO" if eo else "single", share_pos_floor_would_bind=np.nan,
                             mean_target_pos=float(np.mean(h[s_TR == 1])),
                             **{k: r[k] for k in ("AUC", "AUPRC", "ECE", "Brier", "TPR", "TPR_Girl", "SexGap", "FPR")}))
        stamp(f"R11 seed {sd}")
    d = pd.DataFrame(rows); show("R11_lambda_by_seed", d)
    show("R11_lambda_summary", d.groupby(["thresholds", "lam"], sort=False).agg(["mean", "std"]).reset_index())


# Survey-weighted logistic regression of the recorded label on sex, year and sex x year, 2016-2024, with Taylor-linearised
# (sandwich) variance using the NSCH design: strata = state x STRATUM x year, one sampled child per household (PSU = record).
# Design-based Wald test of the 8 interaction terms, reported as an F statistic with design df = #PSU - #strata.
if RUN3["R13"]:
    D = pd.concat([TR.assign(s=s_TR), VA.assign(s=s_VA), TE.assign(s=s_TE)], ignore_index=True)
    w = D.FWC.values.astype(float); y = D.s.values.astype(float)
    yrs = pd.get_dummies(D.YEAR.astype(str), drop_first=True).astype(float); girl = (D.SEX == "Girl").astype(float).values[:, None]
    X = np.hstack([np.ones((len(D), 1)), yrs.values, girl, yrs.values * girl]); k_int = yrs.shape[1]
    b = np.zeros(X.shape[1])
    for it in range(50):
        p = 1 / (1 + np.exp(-X @ b)); H = (X * (w * p * (1 - p))[:, None]).T @ X; g = X.T @ (w * (y - p))
        step = np.linalg.solve(H, g); b += step
        if np.max(np.abs(step)) < 1e-10: break
    p = 1 / (1 + np.exp(-X @ b)); U = X * (w * (y - p))[:, None]
    strat = (D.FIPSST.fillna(0).astype(int).astype(str) + "_" + D.STRATUM.astype(str).fillna("0") + "_" + D.YEAR.astype(int).astype(str)).astype(str).values
    codes, inv = np.unique(strat, return_inverse=True)
    Ubar = np.zeros((len(codes), U.shape[1])); np.add.at(Ubar, inv, U); nh = np.bincount(inv).astype(float)
    Ubar /= nh[:, None]; Uc = U - Ubar[inv]; fpc = (nh / np.maximum(nh - 1, 1))[inv]
    Mmat = (Uc * fpc[:, None]).T @ Uc; Hinv = np.linalg.inv(H); V = Hinv @ Mmat @ Hinv
    idx = np.arange(X.shape[1] - k_int, X.shape[1]); bi = b[idx]; Vi = V[np.ix_(idx, idx)]
    Wald = float(bi @ np.linalg.solve(Vi, bi)); df_design = len(D) - len(codes)
    F = Wald / k_int; pF = float(stats.f.sf(F, k_int, df_design)); pchi = float(stats.chi2.sf(Wald, k_int))
    # Rao-Scott style comparison: naive (model-based) variance with normalised weights
    wn = w / w.mean(); Hn = (X * (wn * p * (1 - p))[:, None]).T @ X; Vn = np.linalg.inv(Hn)
    Wn = float(bi @ np.linalg.solve(Vn[np.ix_(idx, idx)], bi))
    res = pd.DataFrame([dict(test="design-based Wald (sex x year), 2016-2024", n=len(D), n_strata=len(codes), df_num=k_int,
                             df_design=df_design, Wald_chi2=Wald, F=F, p_F=pF, p_chi2=pchi,
                             naive_model_based_Wald=Wn, design_effect_ratio=Wn / Wald)])
    coef = pd.DataFrame(dict(term=["const"] + [f"year {c}" for c in yrs.columns] + ["girl"] + [f"girl x {c}" for c in yrs.columns],
                             beta=b, se=np.sqrt(np.diag(V))))
    ratio = D.assign(w=w).groupby(["YEAR", "SEX"]).apply(lambda g: np.average(g.s, weights=g.w)).unstack()
    ratio["boy_girl_ratio"] = ratio["Boy"] / ratio["Girl"]
    show("R13_design_wald_sex_year", res); show("R13_coefficients", coef); show("R13_prevalence_by_year_sex", ratio.reset_index())
    stamp("R13 done")


# All MLP methods share the architecture (one-hot/standardised A+B inputs, ReLU 128-64), Adam (lr 1e-3, weight decay 1e-4),
# 20 epochs, batch 4096, logistic loss, no tuning. LightGBM ERM/CLiP-PU and SAR-EM are reported for reference.
def mlp_soft(target, seed, epochs=20, bs=4096, lr=1e-3, wd=1e-4, weight=None):
    rng = np.random.default_rng(seed); X = lin_X(TR); Xv = lin_X(VT); d = X.shape[1]
    sizes = [d, 128, 64, 1]; Wt = [rng.normal(0, np.sqrt(2 / a), (a, b)).astype(np.float32) for a, b in zip(sizes[:-1], sizes[1:])]
    Bs = [np.zeros(b, np.float32) for b in sizes[1:]]
    mW = [np.zeros_like(x) for x in Wt]; vW = [np.zeros_like(x) for x in Wt]; mB = [np.zeros_like(x) for x in Bs]; vB = [np.zeros_like(x) for x in Bs]
    sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))
    tg = np.asarray(target, np.float32); wt = np.ones(len(X), np.float32) if weight is None else (weight / weight.mean()).astype(np.float32)
    def fwd(x):
        h = [x]
        for k in range(3):
            z = h[-1] @ Wt[k] + Bs[k]; h.append(np.maximum(z, 0) if k < 2 else z)
        return h
    t_ = 0
    for ep in range(epochs):
        perm = rng.permutation(len(X))
        for i in range(0, len(X), bs):
            j = perm[i:i + bs]; h = fwd(X[j]); dz = ((sig(h[-1].ravel()) - tg[j]) * wt[j] / len(j))[:, None].astype(np.float32)
            gW, gB = [None] * 3, [None] * 3
            for k in (2, 1, 0):
                gW[k] = h[k].T @ dz; gB[k] = dz.sum(0)
                if k > 0: dz = (dz @ Wt[k].T) * (h[k] > 0)
            t_ += 1
            for k in range(3):
                for prm, g, m_, v_ in ((Wt, gW[k] + wd * Wt[k], mW, vW), (Bs, gB[k], mB, vB)):
                    m_[k] = 0.9 * m_[k] + 0.1 * g; v_[k] = 0.999 * v_[k] + 0.001 * g * g
                    prm[k] -= lr * (m_[k] / (1 - 0.9 ** t_)) / (np.sqrt(v_[k] / (1 - 0.999 ** t_)) + 1e-8)
    return sig(fwd(Xv)[-1].ravel())

def paired_boot(y, preds, w, sex, thrs, ref, groups, n=NB, seed=0):
    """Design (stratified) paired bootstrap of method - ref for AUC, AUPRC, ECE, Brier, TPR, TPR_Girl, SexGap."""
    rng = np.random.default_rng(seed); FA = {m: FastAUC(p) for m, p in preds.items()}
    def mets(m, i, wb):
        p = preds[m]; t_ = np.array([thrs[m][g] for g in sex]) if isinstance(thrs[m], dict) else np.full(len(p), thrs[m]); yh = p > t_
        r = dict(AUC=FA[m](y, wb), Brier=float(np.average((p - y) ** 2, weights=wb)), TPR=wtpr(y, yh, wb))
        r["AUPRC"] = average_precision_score(y[i], p[i], sample_weight=w[i]); r["ECE"] = wece(y[i], p[i], w[i])
        for g in ("Boy", "Girl"): mm = sex == g; r[f"TPR_{g}"] = wtpr(y[mm], yh[mm], wb[mm])
        r["SexGap"] = abs(r["TPR_Boy"] - r["TPR_Girl"]); return r
    out = {m: [] for m in preds if m != ref}
    for _ in range(n):
        i = strat_sample(groups, rng); wb = np.bincount(i, minlength=len(y)).astype(float) * w
        base = mets(ref, i, wb)
        for m in out:
            r = mets(m, i, wb); out[m].append({k: r[k] - base[k] for k in base})
    rows = []
    for m, L in out.items():
        D_ = pd.DataFrame(L)
        for k in D_:
            v = D_[k].values; rows.append(dict(method=m, vs=ref, metric=k, diff=v.mean(), lo=np.percentile(v, 2.5), hi=np.percentile(v, 97.5)))
    return pd.DataFrame(rows)

if RUN3["R12"]:
    rows, B = [], []
    for sd in SEEDS3:
        h = helper(sd, s_TR); c = np.clip(c_rows(s_TR, s_VA), 0.05, 1.0); pi = prior_from_c(s_TR, c)
        P = {}
        P["ERM (MLP)"] = cache(f"r12_erm_mlp_{sd}", lambda: mlp_soft(s_TR.astype(float), sd))
        P["uPU (MLP)"] = cache(f"upu2_{sd}", lambda: pu_mlp(s_TR, pi, nn=False, seed=sd))
        P["nnPU (MLP)"] = cache(f"nnpu2_{sd}", lambda: pu_mlp(s_TR, pi, nn=True, seed=sd))
        P["Distillation c=1 (MLP)"] = cache(f"r12_dist_mlp_{sd}", lambda: mlp_soft(h, sd))
        P["CLiP-PU (MLP)"] = cache(f"r12_clip_mlp_{sd}", lambda: mlp_soft(soft_target(s_TR, h, c), sd))
        P["ERM (LightGBM)"] = cache(f"erm_{sd}_{int(s_TR.sum())}", lambda: lgb_pred(lgb_fit(TR[cols], s_TR, sd), VT[cols]))
        P["CLiP-PU (LightGBM)"] = cache(f"r11_lam0.5_{sd}", lambda: lgb_pred(lgb_fit(TR[cols], soft_target(s_TR, h, c), sd, soft=True), VT[cols]))
        P["SAR-EM (LightGBM)"] = cache(f"saram_{sd}", lambda: sar_em(sd, s_TR, s_VA))
        for nm, p in P.items():
            for eo in (False, True):
                rows.append(dict(seed=sd, method=nm + (" + EO" if eo else ""), **eval_vt(p, s_VA, eo=eo)))
        pt = {k: P[k][nV:] for k in ("ERM (MLP)", "uPU (MLP)", "nnPU (MLP)", "Distillation c=1 (MLP)", "CLiP-PU (MLP)")}
        th = {k: thresholds(P[k], s_VA) for k in pt}
        b = paired_boot(s_TE, pt, w_TE, sex_TE, th, "CLiP-PU (MLP)", TE_groups, seed=sd); b["seed"] = sd; B.append(b)
        stamp(f"R12 seed {sd}")
    d = pd.DataFrame(rows); keep = ["AUC", "AUPRC", "ECE", "Brier", "TPR", "TPR_Girl", "SexGap", "FPR", "MaxGap_SexRace"]
    show("R12_mlp_family_by_seed", d[["seed", "method"] + keep])
    show("R12_mlp_family_summary", d.groupby("method", sort=False)[keep].agg(["mean", "std"]).reset_index())
    show("R12_paired_bootstrap", pd.concat(B))


# Step contrast S_F = AUC_F(positives diagnosed >= 2 y earlier) - AUC_F(0-1 y), both against all negatives.
# Excess E_F = S_F - S_ref with reference A+Bfunc. Also the linear slope over 4 bins (as in Sect. 3.2) and a piecewise
# (hinge at 2 y) trend over single years since diagnosis. Raw and age-matched negatives. 1000 design-based (stratified)
# bootstrap replicates; scores = mean of 3 seeds. One-sided p-values with Holm adjustment within each family.
if RUN3["R14"]:
    tiers = ["A", "A+Bfunc", "A+B", "A+B+C", "C_only"]
    PT = {t: np.mean([cache(f"r14_tier_{t}_{sd}", lambda: lgb_pred(lgb_fit(TR[T[t]], s_TR, sd), TE[T[t]])) for sd in SEEDS3], axis=0) for t in tiers}
    stamp("R14 tier models ready")
    since = (TE.SC_AGE_YEARS - TE.K2Q35A_1_YEARS).values.astype(float); pos = s_TE == 1; neg = ~pos
    age = TE.SC_AGE_YEARS.values.astype(int)
    fine = [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 6), (7, 9), (10, 17)]
    fine_x = np.array([0, 1, 2, 3, 4, 5.5, 8, 11.5])
    coarse = [(0, 1), (2, 3), (4, 6), (7, 17)]; coarse_x = np.array([0.5, 2.5, 5.0, 9.0])
    step = [(0, 1), (2, 17)]
    masks = {b: pos & (since >= b[0]) & (since <= b[1]) for b in set(fine + coarse + step)}
    FA = {t: FastAUC(PT[t]) for t in tiers}
    def bin_auc(t, wv, b, agematch):
        m = neg | masks[b]; w = np.where(m, wv, 0.0)
        if agematch:
            pa = np.bincount(age[masks[b]], w[masks[b]], 18); na = np.bincount(age[neg], w[neg], 18)
            ratio = np.where(na > 0, (pa / max(pa.sum(), 1e-12)) / np.maximum(na / na.sum(), 1e-12), 0)
            w = np.where(neg, w * ratio[age], w)
        return FA[t](s_TE, w)
    def hinge(x, a, nw):
        Xh = np.c_[np.ones(len(x)), np.minimum(x, 2), np.maximum(x - 2, 0)]; Wd = np.diag(nw)
        return np.linalg.lstsq(np.sqrt(Wd) @ Xh, np.sqrt(Wd) @ a, rcond=None)[0]
    npos_fine = np.array([masks[b].sum() for b in fine], float)
    def all_stats(wv, agematch):
        out = {}
        for t in tiers:
            sc = bin_auc(t, wv, (2, 17), agematch) - bin_auc(t, wv, (0, 1), agematch)
            ac = np.array([bin_auc(t, wv, b, agematch) for b in coarse]); af = np.array([bin_auc(t, wv, b, agematch) for b in fine])
            hb = hinge(fine_x, af, npos_fine)
            out[t] = dict(step=sc, slope=np.polyfit(coarse_x, ac, 1)[0], early=hb[1], late=hb[2], **{f"AUC_{b[0]}-{b[1]}": v for b, v in zip(fine, af)})
        return out
    rng = np.random.default_rng(2026); res, curves = [], []
    for agematch in (False, True):
        s0 = all_stats(w_TE, agematch); BS = []
        for bb in range(NB):
            i = strat_sample(TE_groups, rng); BS.append(all_stats(np.bincount(i, minlength=len(TE)).astype(float) * w_TE, agematch))
        for t in tiers:
            curves.append(dict(age_matched=agematch, tier=t, **{k: v for k, v in s0[t].items() if k.startswith("AUC_")}))
            for stat in ("step", "slope", "early", "late"):
                bt = np.array([x[t][stat] for x in BS]); br = np.array([x["A+Bfunc"][stat] for x in BS]); ex = bt - br
                res.append(dict(age_matched=agematch, tier=t, statistic=stat, value=s0[t][stat], lo=np.percentile(bt, 2.5), hi=np.percentile(bt, 97.5),
                                excess_vs_Bfunc=s0[t][stat] - s0["A+Bfunc"][stat], excess_lo=np.percentile(ex, 2.5), excess_hi=np.percentile(ex, 97.5),
                                p_one_sided=float(np.mean(ex <= 0)) if t != "A+Bfunc" else np.nan))
        stamp(f"R14 agematch={agematch}")
    d = pd.DataFrame(res)
    d["p_holm"] = np.nan  # Holm within (age_matched, statistic) over the 4 tiers tested against the reference
    for (am, st), g in d[d.tier != "A+Bfunc"].groupby(["age_matched", "statistic"]):
        o = g.p_one_sided.sort_values(); m_ = len(o); adj = np.maximum.accumulate([(m_ - k) * v for k, v in enumerate(o.values)])
        d.loc[o.index, "p_holm"] = np.minimum(adj, 1.0)
    npos = pd.DataFrame([dict(bin=f"{b[0]}-{b[1]}", n_pos=int(masks[b].sum())) for b in fine + step])
    show("R14_lst_step_piecewise", d); show("R14_auc_by_year_since_dx", pd.DataFrame(curves)); show("R14_bin_sizes", npos)


# Truth = recorded diagnosis; positives hidden with mechanism M1 in training and validation years. Violations:
# A1 false-positive labels (0.5%, 1% of true negatives labelled), A2/c: group-specific, time-dependent and cell-wise random
# misspecification of c, A3 prevalence drift (30% of true-positive girls removed from 2016-2018), A4 over-confident Helper.
M1 = "M1 group (sex, race, year)"
if RUN3["R15"]:
    rows = []
    for sd in SEEDS3:
        rng = np.random.default_rng(500 + sd)
        sh = hide(TR, s_TR, M1, sd); sv = hide(VA, s_VA, M1, sd + 100)
        hh = cache(f"r15_helper_base_{sd}", lambda: helper_oof(TR, sh, HELPER_COLS, sd))
        c0 = np.clip(c_rows(sh, sv), 0.05, 1.0)
        yr = TR.YEAR.values; girl = (TR.SEX == "Girl").values
        cell = (TR.SEX + "_" + TR.YEAR.astype(str)).values; ucell = np.unique(cell); noise = dict(zip(ucell, rng.uniform(0.8, 1.2, len(ucell))))
        sc = {"Base (assumptions hold)": dict(c=c0),
              "c misspecified by group (girls x1.2, boys x0.8)": dict(c=c0 * np.where(girl, 1.2, 0.8)),
              "c misspecified by year (x0.8 in 2016 to x1.2 in 2021)": dict(c=c0 * (0.8 + 0.4 * (yr - 2016) / 5)),
              "c misspecified per cell (random x0.8-1.2)": dict(c=c0 * np.array([noise[k] for k in cell])),
              "Over-confident Helper (logit x3)": dict(c=c0, h=sharpen(hh, 3.0))}
        for nm, s_ in sc.items():
            p, t, _, _ = general_clip(TR, sh, VA, sv, sd, cols, helper_p=s_.get("h", hh), c=s_["c"])
            for eo in (False, True):
                rows.append(dict(seed=sd, scenario=nm, method="CLiP-PU" + (" + EO" if eo else ""), **eval_vt(p, sv, eo=eo)))
        p = cache(f"r15_erm_base_{sd}", lambda: lgb_pred(lgb_fit(TR[cols], sh, sd), VT[cols]))
        for eo in (False, True): rows.append(dict(seed=sd, scenario="Base (assumptions hold)", method="ERM" + (" + EO" if eo else ""), **eval_vt(p, sv, eo=eo)))
        # A1: false positives
        for rate in (0.005, 0.01):
            fp_tr = (s_TR == 0) & (rng.random(len(TR)) < rate); fp_va = (s_VA == 0) & (rng.random(len(VA)) < rate)
            sh2 = np.maximum(sh, fp_tr.astype(int)); sv2 = np.maximum(sv, fp_va.astype(int))
            nm = f"False-positive labels ({rate:.1%} of negatives)"
            p, _, _, _ = general_clip(TR, sh2, VA, sv2, sd, cols)
            pe = lgb_pred(lgb_fit(TR[cols], sh2, sd), VT[cols])
            for eo in (False, True):
                rows.append(dict(seed=sd, scenario=nm, method="CLiP-PU" + (" + EO" if eo else ""), **eval_vt(p, sv2, eo=eo)))
                rows.append(dict(seed=sd, scenario=nm, method="ERM" + (" + EO" if eo else ""), **eval_vt(pe, sv2, eo=eo)))
        # A3: prevalence drift for girls (true positives removed in early years -> true prevalence rises over time)
        drop = girl & (s_TR == 1) & (yr <= 2018) & (rng.random(len(TR)) < 0.3); keep_ = ~drop
        TRd = TR[keep_].reset_index(drop=True); shd = sh[keep_]
        hd = helper_oof(TRd, shd, HELPER_COLS, sd)
        cd = estimate_c(TRd, shd, VA, sv, "sex_year", 1.0)[0]
        p, _, _, _ = general_clip(TRd, shd, VA, sv, sd, cols, helper_p=hd, c=cd)
        pe = lgb_pred(lgb_fit(TRd[cols], shd, sd), VT[cols])
        nm = "Prevalence drift (girls, 2016-2018 true positives -30%)"
        for eo in (False, True):
            rows.append(dict(seed=sd, scenario=nm, method="CLiP-PU" + (" + EO" if eo else ""), **eval_vt(p, sv, eo=eo)))
            rows.append(dict(seed=sd, scenario=nm, method="ERM" + (" + EO" if eo else ""), **eval_vt(pe, sv, eo=eo)))
        stamp(f"R15 seed {sd}"); pd.DataFrame(rows).to_csv(f"{OUT5}/R15_partial.csv", index=False)
    d = pd.DataFrame(rows); keep = ["AUC", "AUPRC", "ECE", "TPR", "TPR_Girl", "SexGap", "FPR"]
    show("R15_assumption_sensitivity_by_seed", d[["seed", "scenario", "method"] + keep])
    show("R15_assumption_sensitivity_summary", d.groupby(["scenario", "method"], sort=False)[keep].agg(["mean", "std"]).reset_index())


# Out-of-fold Platt recalibration of the Helper (5 folds: logistic regression of s on logit(h) fitted on the other folds).
# For Helper temperatures T in {1, 1.5, 2, 3, 5} and 3 seeds we compare raw vs recalibrated Helper, and evaluate the
# candidate rule "recalibrate when E[(h/c - 1)+] > tau" for tau in {5e-4, 1e-3, 2e-3, 3e-3}, judging "recalibration helped"
# separately on the validation year (2022) and the test years (2023-2024).
def recal_oof(h, s, seed, k=5):
    z = np.log(h / (1 - h)).reshape(-1, 1); out = np.zeros(len(h))
    for a, b in KFold(k, shuffle=True, random_state=seed).split(z):
        lr_ = LogisticRegression(C=1e6, max_iter=500).fit(z[a], s[a]); out[b] = lr_.predict_proba(z[b])[:, 1]
    return np.clip(out, 1e-4, 1 - 1e-4)
if RUN3["R16"]:
    rows = []
    for sd in SEEDS3:
        h0 = helper(sd, s_TR); c = np.clip(c_rows(s_TR, s_VA), 0.05, 1.0)
        for T_ in (1.0, 1.5, 2.0, 3.0, 5.0):
            hT = h0 if T_ == 1.0 else sharpen(h0, T_)
            for kind, hh in (("raw", hT), ("recalibrated", recal_oof(hT, s_TR, sd))):
                t = soft_target(s_TR, hh, c); p = lgb_pred(lgb_fit(TR[cols], t, sd, soft=True), VT[cols])
                r = eval_vt(p, s_VA); rEO = eval_vt(p, s_VA, eo=True)
                rows.append(dict(seed=sd, temperature=T_, helper=kind, clip_mass=float(np.average(np.maximum(hh / c - 1, 0), weights=TR.W)),
                                 share_clipped=float(np.average(hh > c, weights=TR.W)), helper_ECE_train=wece(s_TR, hh, TR.W.values),
                                 mean_target=float(np.average(t, weights=TR.W)), implied_prev_s_over_c=float(np.average(s_TR / c, weights=TR.W)),
                                 ECE_val=wece(s_VA, p[:nV], w_V), ECE_test=r["ECE"], AUC=r["AUC"], Brier=r["Brier"], TPR_Girl=r["TPR_Girl"],
                                 SexGap=r["SexGap"], SexGap_EO=rEO["SexGap"]))
        stamp(f"R16 seed {sd}")
    d = pd.DataFrame(rows); show("R16_recalibration_by_seed", d)
    show("R16_recalibration_summary", d.groupby(["temperature", "helper"]).mean(numeric_only=True).reset_index())
    rawh = d[d.helper == "raw"].set_index(["seed", "temperature"]); rc = d[d.helper == "recalibrated"].set_index(["seed", "temperature"])
    rule = []
    for tau in (5e-4, 1e-3, 2e-3, 3e-3):
        flag = rawh.clip_mass > tau
        for split in ("val", "test"):
            helped = rc[f"ECE_{split}"] < rawh[f"ECE_{split}"]
            rule.append(dict(tau=tau, judged_on=split, n_cases=len(flag), n_flagged=int(flag.sum()), n_helped=int(helped.sum()),
                             flagged_and_helped=int((flag & helped).sum()), not_flagged_and_not_helped=int((~flag & ~helped).sum()),
                             accuracy=float(np.mean(flag == helped))))
    show("R16_warning_rule", pd.DataFrame(rule))


if RUN3["R18"]:
    rows, B = [], []
    for sd in SEEDS10:
        h = helper(sd, s_TR); c = np.clip(c_rows(s_TR, s_VA), 0.05, 1.0)
        P = {"ERM (LightGBM)": cache(f"erm_{sd}_{int(s_TR.sum())}", lambda: lgb_pred(lgb_fit(TR[cols], s_TR, sd), VT[cols])),
             "Distillation c=1": cache(f"r11_distill_pure_{sd}", lambda: lgb_pred(lgb_fit(TR[cols], h, sd, soft=True), VT[cols])),
             "SAR-EM": cache(f"saram_{sd}", lambda: sar_em(sd, s_TR, s_VA)),
             "CLiP-PU": cache(f"r11_lam0.5_{sd}", lambda: lgb_pred(lgb_fit(TR[cols], soft_target(s_TR, h, c), sd, soft=True), VT[cols]))}
        for nm, p in P.items():
            for eo in (False, True): rows.append(dict(seed=sd, method=nm + (" + EO" if eo else ""), **eval_vt(p, s_VA, eo=eo)))
        pt = {k: v[nV:] for k, v in P.items()}
        for eo in (False, True):
            th = {k: thresholds(v, s_VA, eo) for k, v in P.items()}
            b = paired_boot(s_TE, pt, w_TE, sex_TE, th, "CLiP-PU", TE_groups, seed=sd); b["seed"] = sd; b["thresholds"] = "EO" if eo else "single"; B.append(b)
        stamp(f"R18 seed {sd}"); pd.DataFrame(rows).to_csv(f"{OUT5}/R18_partial.csv", index=False)
    d = pd.DataFrame(rows); keep = ["AUC", "AUPRC", "ECE", "Brier", "TPR", "TPR_Girl", "SexGap", "FPR"]
    show("R18_ten_seeds_by_seed", d[["seed", "method"] + keep])
    show("R18_ten_seeds_summary", d.groupby("method", sort=False)[keep].agg(["mean", "std"]).reset_index())
    b = pd.concat(B); show("R18_paired_bootstrap_by_seed", b)
    good = {"AUC": 1, "AUPRC": 1, "TPR": 1, "TPR_Girl": 1, "TPR_Boy": 1, "ECE": -1, "Brier": -1, "SexGap": -1}
    b["clip_better_sig"] = [(r.hi < 0) if good.get(r.metric, 1) > 0 else (r.lo > 0) for r in b.itertuples()]  # diff = method - CLiP
    show("R18_seeds_significant", b.groupby(["thresholds", "method", "metric"]).agg(mean_diff=("diff", "mean"), seeds_clip_sig_better=("clip_better_sig", "sum"), n_seeds=("seed", "nunique")).reset_index())


if RUN3["R19"]:
    rows = []
    for sd in SEEDS3:
        h = helper(sd, s_TR); c = np.clip(c_rows(s_TR, s_VA), 0.05, 1.0); wtr = TR.W.values
        def helper_w():
            oof = np.zeros(len(TR))
            for f, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=sd).split(TR, s_TR)):
                m = lgb_fit(TR.iloc[a][HELPER_COLS], s_TR[a], sd + f, sample_weight=wtr[a]); oof[b] = lgb_pred(m, TR.iloc[b][HELPER_COLS])
            return np.clip(oof, 1e-4, 1 - 1e-4)
        hw = cache(f"r19_helper_w_{sd}", helper_w)
        P = {"ERM unweighted": cache(f"erm_{sd}_{int(s_TR.sum())}", lambda: lgb_pred(lgb_fit(TR[cols], s_TR, sd), VT[cols])),
             "ERM survey-weighted": lgb_pred(lgb_fit(TR[cols], s_TR, sd, sample_weight=wtr), VT[cols]),
             "CLiP-PU unweighted": cache(f"r11_lam0.5_{sd}", lambda: lgb_pred(lgb_fit(TR[cols], soft_target(s_TR, h, c), sd, soft=True), VT[cols])),
             "CLiP-PU survey-weighted": lgb_pred(lgb_fit(TR[cols], soft_target(s_TR, hw, c), sd, soft=True, sample_weight=wtr), VT[cols])}
        for nm, p in P.items():
            for eo in (False, True): rows.append(dict(seed=sd, method=nm + (" + EO" if eo else ""), **eval_vt(p, s_VA, eo=eo)))
        stamp(f"R19 seed {sd}")
    d = pd.DataFrame(rows); keep = ["AUC", "AUPRC", "ECE", "Brier", "TPR", "TPR_Girl", "SexGap", "FPR"]
    show("R19_weighting_summary", d.groupby("method", sort=False)[keep].agg(["mean", "std"]).reset_index())

if RUN3["R20"]:
    rows = []; groups_def = {"sex x race": TE.SEX + " | " + TE.RACE4, "sex x poverty": TE.SEX + " | " + TE.POOR,
                             "sex x insurance": TE.SEX + " | " + TE.INS, "sex x race x poverty": TE.SEX + " | " + TE.RACE4 + " | " + TE.POOR}
    for sd in SEEDS3:
        h = helper(sd, s_TR); c = np.clip(c_rows(s_TR, s_VA), 0.05, 1.0)
        P = {"ERM (LightGBM)": cache(f"erm_{sd}_{int(s_TR.sum())}", lambda: lgb_pred(lgb_fit(TR[cols], s_TR, sd), VT[cols])),
             "SAR-EM": cache(f"saram_{sd}", lambda: sar_em(sd, s_TR, s_VA)),
             "CLiP-PU": cache(f"r11_lam0.5_{sd}", lambda: lgb_pred(lgb_fit(TR[cols], soft_target(s_TR, h, c), sd, soft=True), VT[cols]))}
        rng = np.random.default_rng(sd); reps = [strat_sample(TE_groups, rng) for _ in range(NB if sd == 0 else 200)]
        for nm, p in P.items():
            for eo in (False, True):
                thr = thresholds(p, s_VA, eo); tt = np.array([thr[g] for g in sex_TE]) if isinstance(thr, dict) else np.full(len(TE), thr)
                yh = p[nV:] > tt
                for gname, gser in groups_def.items():
                    gv = gser.values
                    for g in np.unique(gv):
                        m = gv == g; npos = int((m & (s_TE == 1)).sum())
                        if npos < 30: continue
                        est = wtpr(s_TE[m], yh[m], w_TE[m])
                        bs = [wtpr(s_TE[i][m[i]], yh[i][m[i]], w_TE[i][m[i]]) for i in reps]
                        rows.append(dict(seed=sd, method=nm + (" + EO" if eo else ""), grouping=gname, group=g, n_pos=npos,
                                         n_children=int(m.sum()), TPR=est, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
        stamp(f"R20 seed {sd}")
    d = pd.DataFrame(rows); show("R20_intersectional_by_seed", d)
    s_ = d.groupby(["method", "grouping", "group"]).agg(n_pos=("n_pos", "first"), TPR=("TPR", "mean"), lo=("lo", "mean"), hi=("hi", "mean")).reset_index()
    show("R20_intersectional_summary", s_)
    gap = s_.groupby(["method", "grouping"]).TPR.agg(lambda v: v.max() - v.min()).rename("max_gap").reset_index()
    mn = s_.groupby(["method", "grouping"]).TPR.min().rename("min_TPR").reset_index()
    show("R20_intersectional_gaps", gap.merge(mn))


if RUN3["R17_T21"]:   # calibration with uncertainty, seeds 0-2 (raw and isotonic-recalibrated on the validation year)
    from sklearn.isotonic import IsotonicRegression
    rows = []
    for sd in SEEDS3:
        h = helper(sd, s_TR); c = np.clip(c_rows(s_TR, s_VA), 0.05, 1.0)
        P = {"ERM": cache(f"erm_{sd}_{int(s_TR.sum())}", lambda: lgb_pred(lgb_fit(TR[cols], s_TR, sd), VT[cols])),
             "CLiP-PU": cache(f"r11_lam0.5_{sd}", lambda: lgb_pred(lgb_fit(TR[cols], soft_target(s_TR, h, c), sd, soft=True), VT[cols]))}
        rng = np.random.default_rng(sd); reps = [strat_sample(TE_groups, rng) for _ in range(NB)]
        for nm, p in P.items():
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p[:nV], s_VA, sample_weight=w_V)
            for kind, q in (("raw", p[nV:]), ("recalibrated", iso.predict(p[nV:]))):
                ece = [wece(s_TE[i], q[i], w_TE[i]) for i in reps]; bri = [np.average((q[i] - s_TE[i]) ** 2, weights=w_TE[i]) for i in reps]
                rows.append(dict(seed=sd, model=f"{nm} ({kind})", ECE=wece(s_TE, q, w_TE), ECE_lo=np.percentile(ece, 2.5), ECE_hi=np.percentile(ece, 97.5),
                                 Brier=float(np.average((q - s_TE) ** 2, weights=w_TE)), Brier_lo=np.percentile(bri, 2.5), Brier_hi=np.percentile(bri, 97.5)))
        stamp(f"R17 T21 seed {sd}")
    d = pd.DataFrame(rows); show("R17_T21_calibration_by_seed", d); show("R17_T21_calibration_summary", d.groupby("model", sort=False).agg(["mean", "std"]).reset_index())

if RUN3["R17_T20"]:   # saturation multiplier M x grouping of c, seeds 0-2
    rows = []
    for sd in SEEDS3:
        h = helper(sd, s_TR)
        for M in (1.0, 1.1, 1.25, 1.5, 2.0):
            for cm in ("sex_year", "sex_race_year", "global_year"):
                c = np.clip(estimate_c(TR, s_TR, VA, s_VA, cm, M)[0], 0.05, 1.0)
                p = lgb_pred(lgb_fit(TR[cols], soft_target(s_TR, h, c), sd, soft=True), VT[cols]); r = eval_vt(p, s_VA)
                rows.append(dict(seed=sd, M=M, c_mode=cm, AUC=r["AUC"], AUPRC=r["AUPRC"], ECE=r["ECE"], SexGap=r["SexGap"]))
        stamp(f"R17 T20 seed {sd}")
    d = pd.DataFrame(rows); show("R17_T20_prior_by_seed", d); show("R17_T20_prior_summary", d.groupby(["M", "c_mode"]).agg(["mean", "std"]).reset_index())

if RUN3["R17_T22"]:   # ADHD and anxiety, seeds 0-2
    rows = []
    for tgt in ("ADHD", "Anxiety"):
        Tt = tiers_for(tgt); vtr, vva, vte = valid_rows(TR, tgt), valid_rows(VA, tgt), valid_rows(TE, tgt)
        tr, va, te = TR[vtr].reset_index(drop=True), VA[vva].reset_index(drop=True), TE[vte].reset_index(drop=True)
        ytr, yva, yte = make_label(tr, tgt), make_label(va, tgt), make_label(te, tgt)
        for sd in SEEDS3:
            for tier in ("A+B", "A+B+C"):
                p = lgb_pred(lgb_fit(tr[Tt[tier]], ytr, sd), te[Tt[tier]]); r = evaluate(yte, p, te.W.values, te)
                rows.append(dict(target=tgt, seed=sd, model=f"LightGBM {tier}", AUC=r["AUC"], AUPRC=r["AUPRC"], ECE=r["ECE"], TPRgap_SEX=r.get("TPRgap_SEX")))
            hp = helper_oof(tr, ytr, Tt["A+B+C"], sd); c = np.clip(estimate_c(tr, ytr, va, yva, "sex_year", 1.0)[0], 0.05, 1.0)
            p = lgb_pred(lgb_fit(tr[Tt["A+B"]], soft_target(ytr, hp, c), sd, soft=True), te[Tt["A+B"]]); r = evaluate(yte, p, te.W.values, te)
            rows.append(dict(target=tgt, seed=sd, model="CLiP-PU A+B", AUC=r["AUC"], AUPRC=r["AUPRC"], ECE=r["ECE"], TPRgap_SEX=r.get("TPRgap_SEX")))
            stamp(f"R17 T22 {tgt} seed {sd}")
    d = pd.DataFrame(rows); show("R17_T22_generality_by_seed", d); show("R17_T22_generality_summary", d.groupby(["target", "model"], sort=False).agg(["mean", "std"]).reset_index())

if RUN3["R17_T26"]:   # Theorem 2/3 bounds vs actual error, all settings, seeds 0-2 (Eq. 6 without floor)
    def oof_fit(X, y, seed, soft, k):
        o = np.zeros(len(X))
        for f, (a, b) in enumerate(KFold(k, shuffle=True, random_state=seed).split(X)):
            m = lgb_fit(X.iloc[a], y[a], seed + f, soft=soft); o[b] = lgb_pred(m, X.iloc[b])
        return np.clip(o, 1e-4, 1 - 1e-4)
    def wm(v): return float(np.average(v, weights=TR.W))
    lam = LAMBDA; rows = []
    for sd in SEEDS3:
        y = s_TR.astype(int); e, _ = keep_prob(TR, M1, sd)
        sh = hide(TR, y, M1, sd); sv = hide(VA, s_VA, M1, sd + 100)
        Py = cache(f"r9_Py_{sd}", lambda: oof_fit(TR[HELPER_COLS], y, sd, False, 5)); eta = cache(f"r9_eta_{sd}", lambda: oof_fit(TR[cols], y, sd, False, 5))
        h = e * Py; gk = group_key(TR, "sex_year")
        c_true = pd.Series(e * y * TR.W.values).groupby(gk.values).sum() / pd.Series(y * TR.W.values).groupby(gk.values).sum(); c = gk.map(c_true).values
        hh0 = cache(f"r15_helper_base_{sd}", lambda: helper_oof(TR, sh, HELPER_COLS, sd)); hd0 = cache(f"r9_helperD_{sd}", lambda: helper_oof(TR, sh, cols, sd))
        c0 = np.clip(c_rows(sh, sv), 0.05, 1.0)
        settings = [("Privileged Helper, estimated c", hh0, c0), ("Privileged Helper, c x 0.8", hh0, np.clip(c0 * .8, .05, 1)),
                    ("Privileged Helper, c x 1.2", hh0, np.clip(c0 * 1.2, .05, 1)), ("Deployable-only Helper", hd0, c0),
                    ("Over-confident Helper (T = 2)", sharpen(hh0, 2.0), c0), ("Privileged Helper, true c", hh0, c)]
        for k_, (name, hh, cc) in enumerate(settings):
            q = np.clip((1 - cc) / cc * hh / (1 - hh), 0, 1)
            t1 = (1 - lam) + lam * np.clip(hh / cc, 0, 1); t0 = (1 - lam) * q + lam * np.clip(hh / cc, 0, 1)
            m_hat = h * t1 + (1 - h) * t0; m_true = np.minimum(1, h / c)
            kap = (1 - lam) * (1 - cc) / (cc * (1 - hh)) + lam / cc; rho = np.quantile(hh, 0.999); kbar = float(np.max(kap[hh <= rho]))
            dc = np.abs(cc - c) / cc
            helper_pt = 2 * wm((kap * (hh - h)) ** 2); c_pt = 2 * wm((h / c * dc) ** 2)
            helper_wc = 2 * kbar ** 2 * wm((hh - h) ** 2); c_wc = 2 * float(dc.max()) ** 2 * wm(eta ** 2)
            t_hat = soft_target(sh, hh, cc)
            f = cache(f"r17_f_{sd}_{k_}", lambda: oof_fit(TR[cols], t_hat, sd + 7, True, 2)); tau = cache(f"r17_tau_{sd}_{k_}", lambda: oof_fit(TR[cols], m_hat, sd + 11, True, 2))
            rows.append(dict(seed=sd, setting=name, share_hhat_gt_chat=wm(hh > cc), target_err_actual=wm((m_hat - m_true) ** 2),
                             target_bound_pointwise=helper_pt + c_pt, target_bound_worstcase=helper_wc + c_wc, kappa_bar=kbar,
                             final_err_actual=wm((f - eta) ** 2), final_bound_pointwise=2 * wm((f - tau) ** 2) + 2 * (helper_pt + c_pt),
                             final_bound_thm3=2 * wm((f - tau) ** 2) + 2 * (helper_wc + c_wc), delta_c=float(dc.max())))
            stamp(f"R17 T26 seed {sd} {name}")
    d = pd.DataFrame(rows); show("R17_T26_bounds_by_seed", d); show("R17_T26_bounds_summary", d.groupby("setting", sort=False).agg(["mean", "std"]).reset_index())

if RUN3["R17_T18"]:   # robustness (label versions, region-out, subsets), seeds 0-2
    rows = []
    def cmp(setting, tr, s_tr, te, s_te, va, s_va, sd, out=None):
        pe = lgb_pred(lgb_fit(tr[cols], s_tr, sd), te[cols]); hp = helper_oof(tr, s_tr, HELPER_COLS, sd)
        c = np.clip(estimate_c(tr, s_tr, va, s_va, "sex_year", 1.0)[0], 0.05, 1.0)
        pc = lgb_pred(lgb_fit(tr[cols], soft_target(s_tr, hp, c), sd, soft=True), te[cols])
        for nm, p in (("LightGBM", pe), ("CLiP-PU", pc)):
            r = evaluate(s_te, p, te.W.values, te); rows.append(dict(setting=setting, seed=sd, model=nm, AUC=r["AUC"], TPRgap_SEX=r.get("TPRgap_SEX"), n_pos=int(s_te.sum())))
    for sd in SEEDS3:
        for L in ("L2", "L3"):
            cmp(f"Label {L}", TR, make_label(TR, version=L), TE, make_label(TE, version=L), VA, make_label(VA, version=L), sd)
        for R in ("Northeast", "Midwest", "South", "West"):
            a, b = (TR.REGION != R).values, (TE.REGION == R).values; v = (VA.REGION != R).values
            cmp(f"Region-out {R}", TR[a].reset_index(drop=True), s_TR[a], TE[b].reset_index(drop=True), s_TE[b], VA[v].reset_index(drop=True), s_VA[v], sd)
        h = helper(sd, s_TR); c = np.clip(c_rows(s_TR, s_VA), 0.05, 1.0)
        pm = {"LightGBM": cache(f"erm_{sd}_{int(s_TR.sum())}", lambda: lgb_pred(lgb_fit(TR[cols], s_TR, sd), VT[cols]))[nV:],
              "CLiP-PU": cache(f"r11_lam0.5_{sd}", lambda: lgb_pred(lgb_fit(TR[cols], soft_target(s_TR, h, c), sd, soft=True), VT[cols]))[nV:]}
        for setting, mask in (("Age 3-5 only", (TE.SC_AGE_YEARS <= 5).values), ("Recently diagnosed (<=1y)", (s_TE == 0) | ((TE.SC_AGE_YEARS - TE.K2Q35A_1_YEARS) <= 1).values)):
            sub = TE[mask].reset_index(drop=True); y_ = s_TE[mask]
            for nm, p in pm.items():
                r = evaluate(y_, p[mask], sub.W.values, sub); rows.append(dict(setting=setting, seed=sd, model=nm, AUC=r["AUC"], TPRgap_SEX=r.get("TPRgap_SEX"), n_pos=int(y_.sum())))
        stamp(f"R17 T18 seed {sd}")
    d = pd.DataFrame(rows); show("R17_T18_robustness_by_seed", d); show("R17_T18_robustness_summary", d.groupby(["setting", "model"], sort=False).agg(["mean", "std"]).reset_index())

if RUN3["R17_T6"]:   # leakage audit, 6 learners x 5 feature sets, seeds 0-2
    rows = []
    for sd in SEEDS3:
        for tier in ("A", "A+Bfunc", "A+B", "A+B+C", "C_only"):
            for mname in BASELINES:
                if mname == "LightGBM": p = cache(f"r14_tier_{tier}_{sd}", lambda: lgb_pred(lgb_fit(TR[T[tier]], s_TR, sd), TE[T[tier]]))
                else: p = fit_predict_baseline(mname, T[tier], TR, TE, s_TR, sd)[0]
                rows.append(dict(seed=sd, model=mname, tier=tier, AUC=wauc(s_TE, p, w_TE)))
            stamp(f"R17 T6 seed {sd} {tier}"); pd.DataFrame(rows).to_csv(f"{OUT5}/R17_T6_partial.csv", index=False)
    d = pd.DataFrame(rows); show("R17_T6_audit_by_seed", d)
    show("R17_T6_audit_summary", d.groupby(["model", "tier"]).AUC.agg(["mean", "std"]).reset_index())


with zipfile.ZipFile(f"{OUT}/results_round3.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in glob.glob(f"{OUT5}/*"): z.write(f, os.path.relpath(f, OUT))
stamp("ALL DONE - saved results_round3.zip")
