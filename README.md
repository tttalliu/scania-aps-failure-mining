# Cost-Sensitive Machine Learning for Air Pressure System Failure Detection in Scania Trucks

Data Mining final project by team **AirSense**: **Saniya (Member A)** and **Asylai (Member B)**.

> **Project status (read this first).** Both members' notebooks (01–07, including the official test evaluation in 05) have been run end-to-end on the real data with no errors after merging `saniya` and `next-i` into one tree; see [Status](#9-status) for the final numbers. Known gaps: report and slides not started. Random Forest/XGBoost tuning in 04b uses `RandomizedSearchCV` (12 of 24 RF combinations, 12 of 32 XGB combinations; Decision Tree's smaller grid of 9 is exhaustive), a deliberate, time-driven choice, not a bug — see section 9 for the exact search spaces. RQ2/RQ3 in notebook 06 now use real numbers from Member A's ablations. Every number below comes from running the notebooks.

## 1. Project summary

**Problem.** Heavy trucks have an Air Pressure System (APS). The task is a *binary diagnostic classification*: given operational measurements of a truck, decide whether a failure is APS-related (positive) or related to another component (negative). Negative does **not** mean a healthy truck. This is not forecasting of when a failure will happen.

**Objective.** Build and compare classifiers that support diagnostic prioritisation under asymmetric error costs, using a leakage-safe protocol.

**Research questions**

1. **RQ1** – Can operational measurements distinguish APS-related failures from other failures better than naive baselines?
2. **RQ2** – How do class weighting and SMOTE affect minority-class detection and validation cost?
3. **RQ3** – Do engineered features, feature selection and PCA improve performance or reduce dimensionality without unacceptable cost?
4. **RQ4** – Does validation-based cost-sensitive threshold optimisation reduce misclassification cost compared with the default threshold?

## 2. Dataset

| Item | Value |
|---|---|
| Name | APS Failure at Scania Trucks |
| Source | UCI Machine Learning Repository, dataset 421: https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks |
| Citation | APS Failure at Scania Trucks (2016). UCI Machine Learning Repository. https://doi.org/10.24432/C51S51 |
| Official split | training file 60,000 rows (59,000 negative, 1,000 positive); test file 16,000 rows (76,000 in total) |
| Predictors | 170 numerical features (anonymised single counters and seven histogram variables with several bins each); missing values are written as `na` |
| Target | `is_aps_failure`: `pos` = 1, `neg` = 0 |
| Class imbalance | positives are about 1.67 % of the official training file |
| Cost metric (benchmark) | total misclassification cost = **10 × FP + 500 × FN** |
| Licence / attribution | UCI lists CC BY 4.0; the original description file also contains a GPL notice. Keep the source attribution and the original description with the data. |

These figures are the *published* dataset facts. Our own audit (duplicates, conflicting labels, missingness per column, outliers) is produced by notebook 01 and has **not been run yet**.

**The raw data is not stored in this repository** (and neither are processed data or fitted models). Everyone downloads the original two-file archive from UCI themselves (see [Setup](#4-setup)). Do not use a combined convenience copy.

## 3. Key decisions and leakage-free protocol

Key decisions (full list D1-D19 kept in a local planning doc, not tracked in this repo):

- **Official test set is used exactly once**, in notebook 05, after the winning model and its threshold are frozen. No other notebook reads test labels. Notebook 07 runs last but uses development data only.
- **Split:** the official training file is split 80/20 (seed 42), stratified; if identical predictor rows exist, a grouped stratified split keeps duplicates together. Cross-validation (grouped stratified 3-fold, seed 42) happens inside the internal training part only.
- **All learned transformations stay inside CV.** Missing-value imputation (+ missing indicators), column filtering (> 70 % missing, constant columns), scaling, mutual-information feature selection, PCA, and SMOTE are fitted on training folds only, inside sklearn/imblearn pipelines. Saved split files contain raw values (NaN kept); nothing is globally imputed or scaled.
- **Features:** engineered features (`missing_count`, `zero_fraction`, histogram-group sum and normalised entropy for groups verified from the headers). Anonymised columns get no invented physical meaning.
- **Models:** Dummy, Logistic Regression, KNN, Decision Tree, Random Forest, XGBoost. Imbalance handling is compared (unweighted vs. balanced weights vs. SMOTE).
- **Tuning and selection:** hyper-parameters are tuned by average precision (CV). The decision threshold minimising 10·FP + 500·FN is chosen on the validation split; the model with the lowest validation cost is selected. The winning pipeline is frozen and **not** refitted on train+validation.
- **Signed log1p (resolved, deviates from D6):** `get_preprocessor(..., signed_log1p=True)` is used for the linear/distance models (LogReg, KNN in 04a) because the counters are extremely right-skewed and LogReg does not converge without it (notebook 03 ablation). Decision Tree / Random Forest / XGBoost in 04b call `get_preprocessor('tree', ...)` with the default `signed_log1p=False`, since tree splits are invariant to a monotone transform and skip it. `get_preprocessor`'s own default stays `False`; each notebook sets it explicitly.
- **Reproducibility:** seed 42, fixed split files, no test leakage, no synthetic scores reported.

## 4. Setup

Requirements: Python 3.11, Git, and (optional) VS Code with the Jupyter extension.

**Windows (PowerShell)**

```powershell
git clone https://github.com/tttalliu/scania-aps-failure-mining
cd scania-aps-failure-mining
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --user --name scania-aps
```

**macOS / Linux (bash or zsh)**

```bash
git clone https://github.com/tttalliu/scania-aps-failure-mining
cd scania-aps-failure-mining
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name scania-aps
```

**Data.** Download the archive from https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks and extract the original files into `data/raw/`:

```
data/raw/aps_failure_training_set.csv
data/raw/aps_failure_test_set.csv
data/raw/aps_failure_description.txt
```

Select the `scania-aps` kernel in VS Code / Jupyter. Notebooks locate the repo root automatically (they look for `src/config.py`), so they work from the repo root or from `notebooks/`. No personal paths are hard-coded.

After the first successful integration run, both members record exact package versions with `python -m pip freeze > requirements-lock.txt` and use the same versions.

## 5. Run order

Exact order: **01 → 02 → 03 → 04a → 04b → 05 → 06 → 07**.

| # | Notebook | Owner | Purpose |
|---|---|---|---|
| 01 | `01_preprocessing_A.ipynb` | Saniya | raw loading, audit, split, processed Parquet |
| 02 | `02_eda_B.ipynb` | Asylai | EDA, statistical tests |
| 03 | `03_feature_engineering_A.ipynb` | Saniya | engineered features, selection, PCA, LogReg ablation |
| 04a | `04a_models_A.ipynb` | Saniya | Dummy, LogReg, KNN, weighting/SMOTE, ablations |
| 04b | `04b_models_B.ipynb` | Asylai | Decision Tree, Random Forest, XGBoost |
| 05 | `05_evaluation_B.ipynb` | Asylai | model comparison, threshold, **single** test evaluation |
| 06 | `06_results_B.ipynb` | Asylai | importance/SHAP, errors, RQ answers |
| 07 | `07_robustness_A.ipynb` | Saniya | development-only robustness and cost sensitivity |

For development runs stop after 04b. Run 05 and 06 only after the model choice is agreed; notebook 07 needs the outputs of 04a (and uses Asylai's models too if they exist).

**Smoke mode.** Before any long run, test the code on a small subsample: set the environment variable `APS_SMOKE=1`. In smoke mode a notebook uses a small subsample, fewer folds/candidates, and writes to `results/smoke/` and `models/smoke/` (git-ignored) so full artifacts are never overwritten. Smoke numbers are not results. Currently implemented in notebooks 03, 04a and 07; Asylai's notebooks should follow the same convention.

Windows (PowerShell), from the repo root:

```powershell
$env:APS_SMOKE = "1"      # smoke mode; remove with: Remove-Item Env:APS_SMOKE
$notebooks = @('01_preprocessing_A.ipynb','02_eda_B.ipynb','03_feature_engineering_A.ipynb','04a_models_A.ipynb','04b_models_B.ipynb')
foreach ($nb in $notebooks) {
    if (!(Test-Path "notebooks/$nb")) { throw "Missing $nb" }
    .\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=scania-aps --ExecutePreprocessor.timeout=-1 "notebooks/$nb"
    if ($LASTEXITCODE -ne 0) { throw "Failed: $nb" }
}
```

macOS / Linux, from the repo root:

```bash
export APS_SMOKE=1        # smoke mode; run `unset APS_SMOKE` for the full run
for nb in 01_preprocessing_A 02_eda_B 03_feature_engineering_A 04a_models_A 04b_models_B; do
  [ -f "notebooks/$nb.ipynb" ] || { echo "Missing $nb"; break; }
  python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=scania-aps \
      --ExecutePreprocessor.timeout=-1 "notebooks/$nb.ipynb" || break
done
```

`--inplace` writes outputs into the notebook files; commit only notebooks you own and mean to commit. Do not run two expensive training sessions at the same time.

## 6. Repository structure

```
scania-aps-failure-mining/
├── README.md
├── CONTRIBUTIONS.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/                  # original UCI files (ignored)
│   └── processed/            # train/val/test.parquet (ignored)
├── notebooks/                # 01 … 07 (see run order)
├── src/
│   ├── config.py             # paths, seed, costs (Asylai)
│   ├── utils.py              # metrics, cost threshold (Asylai)
│   ├── features.py           # feature engineering and preprocessor (Saniya)
│   └── weighted_xgb.py       # per-fold class-imbalance weighting for XGBoost (Asylai)
├── models/                   # fitted joblib pipelines (ignored)
├── results/                  # small metrics JSON, CSV summaries, figures
├── report/                   # Final_Report.docx / .pdf
└── slides/
```

Shared contracts: processed splits hold 170 raw predictors + `is_aps_failure` + `row_id` (+ `group_id`); each model saves `models/<name>.joblib`, `results/metrics_<name>.json`, `results/val_predictions_<name>.csv` (`row_id, y_true, probability`) with names `dummy`, `logreg`, `knn`, `decision_tree`, `random_forest`, `xgboost`. Custom transformers must live in `src/` so that joblib can reload pipelines.

## 7. Who does what

| ID | Task | Owner |
|---|---|---|
| T1 | Problem, research questions, dataset description, source citation | Saniya |
| T2 | Notebook 01: raw loading, audit, duplicates, split, processed data | Saniya |
| T3 | Notebook 03 + `src/features.py`: imputation, engineered features, selection, PCA, stable interfaces | Saniya |
| T4 | Notebook 04a: baselines, LogReg, KNN, weighting/SMOTE, feature ablations | Saniya |
| T5 | Notebook 07: development-only robustness and sensitivity | Saniya |
| T6 | Repo setup, `config.py`, `utils.py`, requirements, README skeleton, Git conventions | Asylai |
| T7 | Notebook 02: EDA, missingness, distributions, correlations, statistical tests | Asylai |
| T8 | Notebook 04b: Decision Tree, Random Forest, XGBoost, tuning, artifacts | Asylai |
| T9 | Notebook 05: comparison, cost thresholds, overfitting, learning curve, final test and CIs | Asylai |
| T10 | Notebook 06: importance/SHAP, errors, RQ answers, limitations/future work | Asylai |

Full task-by-task status, honest done/not-done notes, real-data run times, and the report/slide assignment per member are in [`CONTRIBUTIONS.md`](CONTRIBUTIONS.md).

## 8. Git workflow

- Branches: **`saniya`** (Saniya), **`next-member`** (Asylai), `main` (shared). Each member commits to their own branch.
- One notebook = one owner. Commit **only your own intended files**, add them by name (`git add path/to/file`), never `git add .` / `-A`. Never commit raw data, processed data, virtual environments, large model binaries or `results/smoke/`.
- Shared files (`src/config.py`, `src/utils.py`, interfaces in `src/features.py`): tell the other person before changing an interface. Do not overwrite the other member's committed work without agreement.
- How and when branches are merged into `main` is to be agreed between Saniya and Asylai (not fixed in the plan).
- Pull the other branch regularly (`git fetch`, then pull) so changes are integrated early.

## 9. Status

As of 2026-12-08, after merging `saniya` + `origin/main` + `origin/next-i`.

**Done (both members, run end-to-end on real data, no errors):** notebooks 01–07, including the official test evaluation in 05. Full-run times (2-core cloud workspace): 01=7s, 02=28s, 03=751s, 04a=527s, 04b=1736s, 05=62s, 06=65s, 07=350s. `APS_SMOKE=1` was run first for every notebook that supports it.

**Data audit (notebook 01):** 60,000 training rows (1,000 positives), 16,000 test rows, 170 predictors; 8.33% of values missing (7 columns above 70%, 1 constant); no duplicate or conflicting-label rows and no train/test overlap; stratified 80/20 split: 48,000 train / 12,000 validation (1.6667% positives in both).

**Validation results (6 models, same split, same `row_id` across all `val_predictions_*.csv`):**

| Model | Val AP | Val cost (tuned threshold) | Per 1,000 |
|---|---:|---:|---:|
| Dummy | 0.017 | 100,000 | 8,333 |
| LogReg (signed log1p) | 0.823 | 8,440 | 703 |
| KNN (k=51, distance) | 0.741 | 10,840 | 903 |
| Decision Tree | 0.694 | 12,540 | 1,045 |
| Random Forest | 0.864 | 6,010 | 501 |
| XGBoost | 0.907 | 6,200 | 517 |

**Winner: Random Forest** (lowest validation cost), threshold 0.1184, frozen before touching the test set.

**Official test result (notebook 05, run once):** AP 0.893, ROC-AUC 0.992, FP 285, FN 19, cost 12,350 (771.9 per 1,000), bootstrap 95% CI for AP [0.867, 0.917]. `exact_predictor_overlap_rows` between test and train+val = 0 (no leakage by row hash).

**Interpretation (notebook 06):** permutation importance and SHAP computed on a validation sample; errors broken down by missingness bin; RQ1 and RQ4 answered with real numbers; **RQ2 and RQ3 are still placeholders** ("insert measured differences") pending Saniya's weighted/SMOTE and raw/engineered/PCA ablation numbers from 04a — needs a short edit by Asylai before the report is written.

**Known gaps:**
- **Hyperparameter search in 04b (decided, not re-run):** Decision Tree uses an exhaustive grid (3x3 = 9 combinations, all evaluated). Random Forest (2x3x2x2 = 24 combinations) and XGBoost (2x3x2x2x2 = 32 combinations) use `RandomizedSearchCV` with `n_iter=12`, i.e. 12 of 24 and 12 of 32 candidates, each scored by 3-fold CV average precision. This is a deliberate time/compute trade-off (04b already takes ~29 min on a 2-core workspace for the candidates actually run) and is recorded as a scope limitation, not re-run with a full grid.
- Report (5–8 pages) and slides (10–15) not started.
- Full clean run from a fresh clone, on the plan's Python 3.11 (this run used Python 3.13 in a cloud workspace), has not been done.
- `requirements-lock.txt` is missing.
- Cross-review between Saniya and Asylai has not happened.
