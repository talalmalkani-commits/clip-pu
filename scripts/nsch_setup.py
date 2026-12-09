# %% [markdown]
# # CLiP-PU: leakage-free autism screening from NSCH survey data
# **Target journal:** Machine Learning (Springer). One notebook does everything: data, leakage audit, baselines,
# CLiP-PU (Helper model -> Final screening model + group- and year-aware PU), robustness, semi-synthetic test,
# prior sweep, ablations, ADHD/anxiety generality, SHAP, all figures and tables.
#
# **How to run on Kaggle**
# 1. Upload the 9 NSCH topical Stata zips (2016-2024) as one Kaggle Dataset and attach it (Add Input).
# 2. Settings: Internet off is fine, accelerator not needed (CPU is enough). Turn **Persistence** on if you want resume.
# 3. Run All. Set `QUICK=True` first for a 10-minute test, then `QUICK=False` for the real run.
# 4. **v2:** `ONLY_NEW=True` (default) runs only the new experiments E9-E12 (~1-1.5 h) and saves `results_nsch_v2_new_only.zip`.
#    Set `ONLY_NEW=False` only if you want to redo everything (E0-E12, ~3-4 h) -> `results_nsch.zip`.
# 5. Download the zip from `/kaggle/working/` and upload it to the project.
#
# Results are cached in `runs/` so a crashed or stopped run resumes where it stopped.

# %%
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
DATA_DIRS = ["/kaggle/input", "./nsch_data", os.environ.get("NSCH_DATA", "./nsch_data")]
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
print("OUT =", OUT, "| QUICK =", QUICK)

# %% [markdown]
# ## 1. Load NSCH 2016-2024 (topical files)

# %%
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

# %% [markdown]
# ## 2. Feature-role taxonomy (Tier A / B / C)
# * **Tier A** fixed before any diagnosis: birth, demographics, family background, neighbourhood, ACEs.
# * **Tier B** child's current health, co-occurring conditions, functioning and behaviour (available at a screening visit).
# * **Tier C** consequences of diagnosis / care: services, special education, CSHCN screener, care coordination, family work impact.
# * Variables that define or follow from the label itself (e.g. K2Q35B/C/D, AUTISMMED) are **removed from every tier**.
# Second annotator: export `tables/feature_tiers.csv`, tag independently, then compute Cohen's kappa (cell at the end).

# %%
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

# %% [markdown]
# ## 3. Labels, splits and metrics

# %%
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

# %% [markdown]
# ## 4. Models: baselines and CLiP-PU
# **CLiP-PU** (Consequence-Leakage-free Privileged PU learning)
# 1. **Helper model** (LightGBM) uses all tiers A+B+C (privileged, training only). Out-of-fold predictions p_s(x) = P(diagnosed | x).
# 2. **Labelling frequency** c_{g,t} = P(diagnosed | autistic, group g, year t) = obs_prev(g,t) / (M * obs_prev(g, reference year)).
#    Assumption: true prevalence per group is stable over 2016-2022; rising diagnosed prevalence = better identification.
# 3. **Soft target** for each training child: diagnosed -> 1; not diagnosed -> q = (1-c)/c * p_s/(1-p_s) (probability of undiagnosed autism).
#    Blend with Helper's corrected posterior: t = (1-lambda)*[s + (1-s) q] + lambda * min(1, p_s / c).
# 4. **Final screening model** (LightGBM, cross-entropy on soft targets) uses only deployable features (Tier A or A+B).
#
# Proposition (sketch): if the Helper is calibrated and labels are SCAR within (g,t), E[t | x] = P(y=1 | x_full), so the Final model
# minimises cross-entropy to P(y=1 | x_A) -- the true-label posterior on deployable features.

# %%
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
    t = np.where(s_tr == 1, np.maximum(t, 0.5 if lam > 0 else 1.0), t)
    m = lgb_fit(tr[final_cols], t, seed, soft=True)
    p = lgb_pred(m, te[final_cols])
    return (p, m, dict(c_g=c_g, p_s=p_s, t=t)) if return_parts else (p, m)

# %%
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

# %% [markdown]
HELPER_COLS = T["A+B+C"]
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
