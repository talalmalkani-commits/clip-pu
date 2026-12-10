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
python run_clipping_and_bounds.py R10               # SCAR test (superseded by the design-based Wald test, R13)
python round3_experiments.py                        # round-3 experiments R11-R20 (set RUN3 at the top to choose)
```

Outputs go to `./nsch_out/revision/` (CSV per experiment and seed); predictions are cached in `./nsch_out/cache/`, so a stopped run resumes. The notebook reproduces the original experiments E0–E12 and R1–R7 in one run (`ONLY_REVISION=True` runs R1–R7 only). Everything runs on a 4-core CPU; no GPU is needed.

## Paper tables and figures → code

Numbers refer to the revised manuscript (release `v1.0-round3`). "Notebook Ex/Rx" is the section of `notebooks/clip_pu_nsch.ipynb` with that name; R1–R7 are also in `scripts/run_revision.py`, R8–R10 in `scripts/run_clipping_and_bounds.py`, R11–R20 in `scripts/round3_experiments.py` (each table is printed between `### BEGIN name` and `### END name` and saved as `nsch_out/tables/round3/<name>.csv`).

| Paper item | Content | Code | Output |
|---|---|---|---|
| Table 1 | Comparison with related methods | literature (no code) | – |
| Table 2, Fig. 2 | Sample and recorded prevalence by year and sex | Notebook E0 | `E0_*` |
| Table 3 | Accounting for the 350 variables | R6 | `R6_variable_accounting.csv`, `data/feature_roles.csv` |
| Table 4 | Labelling frequency c(g, t) | Notebook E0 / `clip_pu.estimate_labelling_frequency` | `E0_*` |
| Table 5 | NSCH vs ADDM prevalence | Notebook E0 | `E0_*` |
| Table 6, Fig. 3 | Leakage audit (3 seeds) | R17 (`R17_T6`), Notebook E1 | `R17_T6_audit_*.csv` |
| Table 7, Fig. 4 | AUC by years since diagnosis | Notebook E10 | `E10_*` |
| Table 8, Fig. 5 | Leakage signature test: step, slope, hinge, Holm | R14 | `R14_lst_step_piecewise.csv`, `R14_auc_by_year_since_dx.csv` |
| Table 9, Fig. 6 | Main comparison (3 seeds) | Notebook E2 | `E2_*` |
| Table 10 | Stratified bootstrap per seed | Notebook E12 | `E12_*` |
| Table 11 | PU and privileged-information baselines (LightGBM and MLP families) | R1, R12 | `R1_*`, `R12_mlp_family_*.csv` |
| Table 12 | Paired comparison within the MLP family | R12 | `R12_paired_bootstrap.csv` |
| Table 13 | Ten-seed paired comparison, 1,000 replicates per seed | R18 | `R18_*.csv` |
| Table 14 | Intersectional sensitivity with n and CIs | R20 | `R20_intersectional_*.csv` |
| Table 15 | Other learners for the Final model | R2 | `R2_*` |
| Table 16, Fig. 7 | Fairness baselines | Notebook E9 | `E9_*` |
| Table 17, Fig. 8 | Semi-synthetic test | Notebook E4 | `E4_*` |
| Table 18, Fig. 9 | Four semi-synthetic labelling mechanisms | R4 | `R4_*` |
| Table 19, Fig. 10 | c misspecified by a common factor | R3 | `R3_misspec_real_by_seed.csv` |
| Table 20 | Group-, time-, cell-specific errors and assumption violations | R15 | `R15_assumption_sensitivity_*.csv` |
| Table 21, Fig. 11 | Robustness (labels, regions, subsets; 3 seeds) | R17 (`R17_T18`), Notebook E3 | `R17_T18_robustness_*.csv` |
| Table 22 | Survey-weighted vs unweighted fitting | R19 | `R19_weighting_summary.csv` |
| Table 23, Fig. 12 | Ablation and λ (Eq. 6, no floor) | R11, Notebook E6 | `R11_lambda_*.csv` |
| Table 24, Fig. 13 | Prior sensitivity (M, grouping of c; 3 seeds) | R17 (`R17_T20`), Notebook E5 | `R17_T20_prior_*.csv` |
| Table 25, Fig. 14 | Calibration (3 seeds) and decision curves | R17 (`R17_T21`), Notebook E11 | `R17_T21_calibration_*.csv` |
| Table 26, Fig. 15 | ADHD and anxiety (same survey; 3 seeds) | R17 (`R17_T22`) | `R17_T22_generality_*.csv` |
| Table 27 | Helper quality | R7 | `R7_*` |
| Table 28, Fig. 16 | Risk factors and SHAP | Notebook E8 | `E8_*` |
| Table 29, Fig. 17a,b | Clipping stress test | R8 | `R8_clipping_by_seed.csv` |
| Table 30 | Helper recalibration and the warning rule | R16 | `R16_*.csv` |
| Table 31, Fig. 17c | Theorems 2 and 3 vs actual error (3 seeds) | R17 (`R17_T26`), R9 | `R17_T26_bounds_*.csv` |
| Sect. 3.5 | Design-based Wald test, sex × year | R13 | `R13_design_wald_sex_year.csv` |
| Fig. 1 | Method overview | drawing | – |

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

- Seeds 0, 1 and 2 for every experiment with randomness (0–9 for the ten-seed comparison, R18); bootstrap replicates use fixed seeds.
- Package versions are pinned in `requirements.txt` (Python 3.12). The round-3 run used Kaggle's CPU image; on Kaggle the notebook can download the NSCH zips from `https://www2.census.gov/programs-surveys/nsch/datasets/<year>/` when internet is on.
- No hyperparameter was tuned on the test years. LightGBM: 600 trees, learning rate 0.03, 31 leaves, min. 50 samples per leaf, subsample 0.8, column sample 0.8, L2 1.0.
- λ = 0.5, M = 1, c clipped to [0.05, 1], Helper scores clipped to [1e-4, 1 − 1e-4].

## Licence

MIT (code). The NSCH data are distributed by the U.S. Census Bureau under its own terms.
