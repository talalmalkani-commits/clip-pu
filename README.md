# CLiP-PU

Code for the paper **"CLiP-PU: Leakage-free Positive-Unlabeled Learning via Privileged Information for Autism Screening"** (submitted to *Machine Learning*).

CLiP-PU learns from labels that record an event (such as a diagnosis) when (i) the event is recorded for only some true positives, at a rate that depends on group and time, and (ii) the training data contain *consequences* of the recorded label that do not exist when the model is used. A cross-fitted **Helper model** sees the consequence features as privileged information and, together with group- and time-specific labelling frequencies, turns the recorded labels into soft positive–unlabeled targets. The **Final screening model** is trained on those targets using only the features available at prediction time. The **leakage signature test (LST)** flags consequence features from the timing of the label alone.

## Repository layout

| Path | Content |
|---|---|
| `clip_pu/core.py` | Stand-alone CLiP-PU: labelling-frequency estimate c(g,t) (Eq. 13), cross-fitted Helper (Eq. 4), soft targets (Eqs. 5–6), clipping diagnostics (Theorem 1), `CLiPPU` class |
| `clip_pu/lst.py` | Leakage signature test with design-based bootstrap, raw and age-matched (Sect. 3.2, Eq. 2) |
| `examples/minimal_example.py` | Runs CLiP-PU on simulated data in about a minute |
| `scripts/nsch_setup.py` | Reads the raw NSCH 2016–2024 topical files, builds the label, assigns feature roles (Tier A/B/C) and the temporal split |
| `scripts/run_revision.py` | Experiments R1–R7: PU and privileged-information baselines, other learners, misspecified c, semi-synthetic mechanisms, LST, variable accounting, Helper quality |
| `scripts/run_clipping_and_bounds.py` | R8 clipping stress test, R9 Theorem 2/3 bounds vs empirical error, R10 test of a single labelling frequency (SCAR) |
| `scripts/round3_experiments.py` | Round-3 experiments R11–R20: λ ablation with Eq. (6) exactly, MLP-family comparison, design-based Wald test, LST step contrast and piecewise trend, assumption sensitivity, Helper recalibration rule, 10-seed main comparison, survey weighting, intersectional fairness, 3 seeds for earlier single-seed tables |
| `scripts/paired_bootstrap.py` | Paired design-based bootstrap (1,000 replicates) for the baseline comparisons |
| `notebooks/clip_pu_nsch.ipynb` | One notebook that runs every experiment (E0–E12, R1–R7, R11–R20) and writes all tables and figures (runs on Kaggle CPU) |
| `data/feature_roles.csv` | Role of each of the 350 NSCH columns (+2 derived), with the reason for every exclusion |

## Data

The National Survey of Children's Health (NSCH) topical public-use files for 2016–2024 are free from the U.S. Census Bureau:
https://www.census.gov/programs-surveys/nsch/data/datasets.html

Download the Stata (`.dta`) topical file of each year (the zip files can be used directly) into `./nsch_data/`, or set `NSCH_DATA=/path/to/files`. File names like `nsch_2019e_topical.dta` or `nsch_2019_topical.dta` are found automatically, inside zips or not.

## Temporal split (fixed)

| Years | Use |
|---|---|
| 2016–2021 | training (Helper cross-fitted with 5 stratified folds inside these years) |
| 2022 | validation and reference year for the labelling frequency; thresholds are set here |
| 2023–2024 | test, used once |

Children aged 3–17 with a valid answer to the autism question: 328,651 (train 193,151; validation 45,249; test 90,251). Survey weights (FWC, normalised within year) are used in all metrics, in c(g,t) and in thresholds, not in model fitting.

## How to reproduce

```bash
pip install -r requirements.txt
python examples/minimal_example.py                  # sanity check, ~1 min
cd scripts
python run_revision.py R1                           # also R2, R3, R4, R5, R6, R7 or all
for s in 0 1 2; do python paired_bootstrap.py $s; done
python run_clipping_and_bounds.py R8                # clipping stress test (Table 25)
python run_clipping_and_bounds.py R9 0              # bounds vs empirical error, all settings (Table 26)
python run_clipping_and_bounds.py R9 1,2            # base setting, seeds 1 and 2
python run_clipping_and_bounds.py R10               # SCAR test (Sect. 3.5)
```

Outputs go to `./nsch_out/revision/` (CSV per experiment and seed); predictions are cached in `./nsch_out/cache/`, so a stopped run resumes. The notebook reproduces the original experiments E0–E12 and R1–R7 in one run (`ONLY_REVISION=True` runs R1–R7 only). Everything runs on a 4-core CPU; no GPU is needed.

## Using CLiP-PU on your own data

```python
from clip_pu import estimate_labelling_frequency, CLiPPU, leakage_signature_test
c_hat, cells = estimate_labelling_frequency(s_train, group_train, year_train, s_ref, group_ref, w_train, w_ref, M=1.0)
model = CLiPPU(lam=0.5, k_folds=5, seed=0).fit(X_deploy_train, X_priv_train, s_train, c_hat)
print(model.diagnostics_)        # share of rows with h > c and clipping mass: report these
p = model.predict_proba(X_deploy_test)
```

Any learner with `fit(X, y)` for targets in [0, 1] can be passed as `final_learner` (the paper also uses logistic regression and XGBoost).

## Reproducibility notes

- Soft targets follow Eq. (6) exactly. An earlier version of the code also floored the target of labelled positives at 0.5; this never binds at λ = 0.5 (the value used for every main result) and was removed in round 3, when the λ ablation was rerun.

- Seeds 0, 1 and 2 for every experiment with randomness; bootstrap replicates use fixed seeds.
- No hyperparameter was tuned on the test years. LightGBM: 600 trees, learning rate 0.03, 31 leaves, min. 50 samples per leaf, subsample 0.8, column sample 0.8, L2 1.0.
- λ = 0.5, M = 1, c clipped to [0.05, 1], Helper scores clipped to [1e-4, 1 − 1e-4].

## Licence

MIT (code). The NSCH data are distributed by the U.S. Census Bureau under its own terms.
