# PROJECT_CONTEXT.md — Data Mining Final Project: Scania APS Failure Classification

## 0. Quick facts

| Item | Value |
|---|---|
| Course | Data Mining — Final Project |
| Team | Two students: Saniya (Member A) and Asylai (Member B) |
| Title | Machine Learning for Air Pressure System Failure Detection in Scania Trucks |
| Dataset | [APS Failure at Scania Trucks](https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks) |
| Citation | APS Failure at Scania Trucks (2016), UCI Machine Learning Repository. https://doi.org/10.24432/C51S51 |
| Task | Binary classification of APS-related versus other component failures |
| Target | `is_aps_failure`: pos = 1, neg = 0 |
| Primary decision metric | Total misclassification cost = 10 FP + 500 FN |
| Repo | https://github.com/tttalliu/scania-aps-failure-mining |
| Branches | Saniya (Member A): `saniya`; Asylai (Member B): `next-member`; shared: `main` |
| Environment | Python 3.11, VS Code/Jupyter, GitHub; English code, notebooks, report and slides |

## 1. Course requirements and coverage

Based on the supplied Data Mining Final Project assignment and original Spotify team plan.

- Group maximum three; two in this team. Recommended minimum 40,000 records and 15 features. Every member explains their contribution.
- Problem, objectives, 2–4 research questions, dataset source and suitability, feature types, missingness and class distribution.
- Explain duplicate handling, missing values, outliers, encoding, scaling, transformation, and sampling/aggregation if applicable.
- EDA: descriptive statistics, distributions, correlations, at least five meaningful figures and five evidence-based conclusions, ANOVA or appropriate alternative statistical test.
- Feature engineering: at least two meaningful new features, feature selection, PCA when appropriate, reasons for retained/removed features.
- Baseline plus at least four classification models; address imbalance; tuning, validation, overfitting checks, model justification; official test only for final evaluation.
- Results: important features, errors, research questions, limitations, at least three future improvements.
- Deliverables: 10–15 slides (plan: 15), approximately 5–8 page report, notebooks/scripts, dataset link, README with setup and exact run order, contribution statement.

## 2. Dataset facts and audit requirements

Published by UCI; operational measurements from Scania heavy trucks. The official training file contains 60,000 rows (59,000 neg, 1,000 pos); the official test file contains 16,000 rows. There are 170 numerical predictors plus the class column (171 total columns). UCI describes seven histogram variables, with multiple bins, and anonymized numerical counters. Missing entries are represented by `na`. The positive class represents APS-related component failures; negative means other component failures, not healthy trucks. The benchmark cost is 10 per false positive and 500 per false negative. UCI lists CC BY 4.0; the original description also contains a GPL notice, so retain the source attribution and original description; do not redistribute raw files in this repo.

| Item | Published / planned |
|---|---|
| Total rows | 76,000 |
| Training positive share | 1.6667% |
| Nominal internal train/val | 48,000 / 12,000 (800 / 200 positives before any row changes) |
| Test | 16,000, original split preserved |
| Raw files | `aps_failure_training_set.csv`, `aps_failure_test_set.csv`, `aps_failure_description.txt` |

**Not yet measured by our team:** duplicate counts, conflicting labels, missingness per column and row, outlier counts, exact post-cleaning split sizes, correlations, class-conditional distributions, all performance metrics. Compute these locally. Do not inspect test outcomes before notebook 05. UCI page: https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks ; download the original two-file archive, not a combined convenience dataset.

## 3. Proposed technical decisions

| ID | Decision and rationale |
|---|---|
| D1 | Binary diagnostic classification, not forecasting future failure time. No timestamps/vehicle IDs are supplied for temporal or vehicle-level validation. |
| D2 | Keep official test separate. Stratify official training 80/20 with seed 42; use stratified CV inside internal train only. |
| D3 | Convert `na` to NaN; map only class labels to 0/1. Predictors numeric; no categorical encoding necessary. Do not treat zero as missing. |
| D4 | Audit duplicates and contradictory labels in development data. Group identical predictor rows into the same partition/CV fold if duplicates exist (StratifiedGroupKFold or equivalent grouped stratified holdout); retain conflicting labels and document ambiguity. Remove exact repeated predictor+label rows only if justified; record all counts. Do not delete official test rows. At final evaluation report train/test exact overlap as limitation; do not tune using it. |
| D5 | Keep missing values in processed Parquet. Fit median imputation and missing indicators inside pipeline on each training fold. Drop columns with >70% missingness and constant columns based on training folds only; compare no missingness filter as an ablation. |
| D6 | Inspect IQR outliers and skew; retain extreme observations because failures may produce them. Robust scaling for linear/KNN; trees use unscaled inputs. No mandatory clipping or log transform; compare signed log1p only if justified by train distributions. |
| D7 | Engineered features: `missing_count`, `zero_fraction` among observed measurements, and histogram group sum and normalized entropy for verified bin groups. Missing fraction is redundant with missing count, so do not use both. For histogram calculations require complete nonnegative bins; zero total produces undefined entropy (NaN). Verify group prefixes against original headers and source description; never invent sensor meanings. |
| D8 | Train-only selection: missingness filter + variance/constant filter, mutual-information ranking and top-k experiment; optionally prune highly correlated pairs based on training MI. Preserve feature names. PCA on imputed, scaled numeric inputs retaining >=95% variance as a separate LogReg experiment, not mandatory for tree models. |
| D9 | Models: DummyClassifier, LogisticRegression, KNeighborsClassifier, DecisionTreeClassifier, RandomForestClassifier, XGBClassifier. |
| D10 | Imbalance: compare unweighted vs balanced LogReg; balanced DT, balanced_subsample RF; XGBoost fold-local neg/pos weight; KNN threshold tuning. SMOTE comparison inside imblearn pipeline after imputation/scaling, never before splitting. Do not combine SMOTE and balanced weights in the main comparison unless justified. |
| D11 | Hyperparameter tuning: average precision (AP, called PR-AUC in team tables; distinguish AP from trapezoidal PR area), stratified/grouped 3-fold CV. Save best parameters, CV results, train/validation probabilities and fitted pipelines. |
| D12 | For each model choose validation threshold minimizing 10FP+500FN. Include all-negative and all-positive endpoints; ties choose higher recall, then higher threshold. Select minimum validation cost, ties higher AP, then simpler model. Report default 0.5 alongside optimized threshold. |
| D13 | To keep threshold matched to probability scale, freeze the winning train-fitted pipeline and validation threshold; do not refit on train+val for primary test evaluation. Any full-data refit would require a separately designed threshold calibration protocol. |
| D14 | Overfitting: train minus validation AP gap >0.05 is a heuristic flag, not proof; report learning curve on development data only. |
| D15 | Test evaluation once after decisions are frozen. Save row-level predictions and metrics; use cached outputs for results notebook. Bootstrap 1,000 stratified resamples of fixed test predictions for AP, F1 and cost per 1,000; intervals conditional on fitted model and observed class counts. |
| D16 | Interpretation: permutation importance on validation data (AP); SHAP sample up to 2,000 validation rows, document method and transformed feature names. Analyze cached test errors without changing model. |
| D17 | Statistical analysis on train only: Mann–Whitney U and rank-biserial effect size for predeclared engineered features; chi-square on class vs missingness category (check expected counts, Fisher exact for sparse 2x2); correct multiple tests with Benjamini–Hochberg. Report effect sizes, not just p-values. |
| D18 | Robustness notebook 07 uses development data only: compare median vs alternative imputation/feature filtering and cost scenarios (e.g. FN penalty 250/500/1000) with independently tuned validation thresholds. No repeated official test selection. |
| D19 | Reproducibility: seed 42, fixed split files, version freeze, deterministic ordering, bounded parallelism, no test leakage, no synthetic reported scores. |

### Research questions (four)

1. RQ1: Can operational measurements distinguish APS-related failures from other failures better than naive baselines?
2. RQ2: How do class weighting and SMOTE affect minority-class detection and validation cost?
3. RQ3: Do engineered features, feature selection and PCA improve performance or reduce dimensionality without unacceptable cost?
4. RQ4: Does validation-based cost-sensitive threshold optimization reduce misclassification cost compared with the default threshold?

## 4. Repository layout and shared contracts

```text
scania-aps-failure-mining/
├── README.md
├── PROJECT_CONTEXT.md
├── CONTRIBUTIONS.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/                      # original two CSVs + description; ignored
│   └── processed/                # train.parquet, val.parquet, test.parquet; ignored
├── notebooks/
│   ├── 01_preprocessing_A.ipynb
│   ├── 02_eda_B.ipynb
│   ├── 03_feature_engineering_A.ipynb
│   ├── 04a_models_A.ipynb
│   ├── 04b_models_B.ipynb
│   ├── 05_evaluation_B.ipynb
│   ├── 06_results_B.ipynb
│   └── 07_robustness_A.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py                 # Asylai (B)
│   ├── utils.py                  # Asylai (B)
│   └── features.py               # Saniya (A)
├── models/                       # fitted joblib pipelines; ignored
├── results/                      # small metrics JSON, CSV summaries, figures
├── report/
└── slides/
```

- All splits contain numeric raw predictor columns, `is_aps_failure`, and stable `row_id` metadata (optional `group_id` for duplicate grouping). Exclude all metadata and target from X. Same ordered predictor schema in all splits. No globally imputed or scaled split files.
- `src/features.py` exposes `build_features(X)` (stateless, DataFrame in/out) and `get_preprocessor(kind, engineered=True, selection=False, pca=False)` returning an sklearn-compatible transformer fitted only inside model pipelines. `kind='linear'` or `'tree'`. Feature engineering is integrated into preprocessor, not applied twice. Saniya (A) publishes a tested interface before Asylai (B) trains models. Any custom transformers must live in `src/features.py` so joblib reload works.
- Each model saves `models/<name>.joblib`, `results/metrics_<name>.json`, `results/val_predictions_<name>.csv` with row_id, y_true, probability. Names: `dummy`, `logreg`, `knn`, `decision_tree`, `random_forest`, `xgboost`. Optional ablations use separate names/subfolder; never overwrite primary artifacts.
- Notebook 05 reads the six model artifacts, verifies validation row IDs and labels, freezes winner/threshold in `results/final_model.json`, saves `results/test_predictions.csv`, `results/test_metrics.json`, figures and `models/final_model.joblib`. Notebook 06 consumes frozen results; no retuning.
- One notebook = one owner; either member can execute the entire pipeline. Commit only intended files. No raw data, virtual environment, large model binaries, or stale Spotify artifacts.

## 5. Starter code and implementation guidance

### 5.1 `src/config.py` (Asylai (B))

```python
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / 'data' / 'raw'
DATA_PROCESSED = ROOT / 'data' / 'processed'
TRAIN_RAW = DATA_RAW / 'aps_failure_training_set.csv'
TEST_RAW = DATA_RAW / 'aps_failure_test_set.csv'
RESULTS = ROOT / 'results'
FIGURES = RESULTS / 'figures'
MODELS = ROOT / 'models'
for path in (DATA_RAW, DATA_PROCESSED, RESULTS, FIGURES, MODELS):
    path.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42
TARGET = 'is_aps_failure'
META = ['row_id', 'group_id']
VALIDATION_SIZE = 0.20
FP_COST, FN_COST = 10, 500
N_JOBS = 2
```

### 5.2 `src/utils.py` (Asylai (B))

```python
import json
import numpy as np
from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score)
from src.config import TARGET, META, FP_COST, FN_COST, RESULTS


def split_xy(df):
    return df.drop(columns=[TARGET, *META], errors='ignore'), df[TARGET]


def compute_metrics(y_true, y_proba, threshold=0.5):
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_proba, dtype=float)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    cost = FP_COST * fp + FN_COST * fn
    return dict(threshold=float(threshold), precision=float(precision_score(y, pred, zero_division=0)),
        recall=float(recall_score(y, pred, zero_division=0)), f1=float(f1_score(y, pred, zero_division=0)),
        roc_auc=float(roc_auc_score(y, p)), pr_auc=float(average_precision_score(y, p)),
        confusion_matrix=[[int(tn), int(fp)], [int(fn), int(tp)]],
        fp=int(fp), fn=int(fn), cost=int(cost), cost_per_1000=float(1000*cost/len(y)))


def best_cost_threshold(y_true, y_proba):
    # Exact O(n log n) search over tied scores; includes all-negative endpoint.
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_proba, dtype=float)
    order = np.argsort(-p, kind='stable')
    y, p = y[order], p[order]
    ends = np.r_[np.flatnonzero(p[:-1] != p[1:]), len(p)-1]
    tp = np.r_[0, np.cumsum(y)[ends]]
    fp = np.r_[0, (ends+1)-np.cumsum(y)[ends]]
    fn = y.sum()-tp
    t = np.r_[np.nextafter(p[0], np.inf), p[ends]]
    costs = FP_COST*fp + FN_COST*fn
    best = np.lexsort((-t, -tp, costs))[0]
    return float(t[best])


def save_metrics(name, best_params, train_metrics, val_metrics, results_dir=RESULTS):
    obj = dict(model=name, best_params=best_params, train=train_metrics, val=val_metrics)
    (results_dir / f'metrics_{name}.json').write_text(json.dumps(obj, indent=2, default=str))
```

Use both default and tuned threshold metrics in notebook 05; compare train/validation AP independent of threshold. The starter functions assume both classes occur and finite nonempty probabilities; verify these conditions in notebooks.

### 5.3 Robust raw CSV loading (Saniya (A))

Official CSVs can have a license preamble. Locate the actual header instead of assuming a fixed skip count.

```python
import pandas as pd
from src.config import TARGET


def load_raw(path):
    with open(path, encoding='utf-8-sig') as f:
        header = next(i for i, line in enumerate(f)
                      if line.strip().split(',')[0].strip('"') == 'class')
    df = pd.read_csv(path, skiprows=header, na_values=['na'])
    assert df.shape[1] == 171, df.shape
    assert set(df['class'].unique()) <= {'pos', 'neg'}
    y = df.pop('class').map({'neg': 0, 'pos': 1}).astype(int)
    df = df.apply(pd.to_numeric, errors='raise')
    df[TARGET] = y
    return df
```

Assign row IDs with distinct train/test prefixes. Audit development duplicates before splitting; if grouped holdout needed, use a deterministic StratifiedGroupKFold with five folds and one fold as validation (record actual sizes and class balance). Preserve test rows, do not summarize test labels during development.

### 5.4 Requirements and `.gitignore`

```text
numpy
pandas
scipy
scikit-learn
imbalanced-learn
matplotlib
seaborn
statsmodels
xgboost
shap
pyarrow
joblib
jupyter
ipykernel
nbconvert
```

After successful integration, record exact package versions with `python -m pip freeze > requirements-lock.txt`. Both members use same versions.

```gitignore
.venv/
__pycache__/
.ipynb_checkpoints/
data/raw/*
data/processed/*
models/*
!data/raw/.gitkeep
!data/processed/.gitkeep
!models/.gitkeep
```

### 5.5 Model tuning (Saniya and Asylai)

| Model | Search space (initial, development only) | Owner |
|---|---|---|
| Dummy | most_frequent and stratified; also analytical all-positive cost reference | Saniya (A) |
| Logistic Regression | C = 0.01, 0.1, 1, 10; L2; max_iter=2000; weighted/unweighted experiment | Saniya (A) |
| KNN | n_neighbors = 15, 31, 51; weights = uniform/distance; scaled | Saniya (A) |
| Decision Tree | max_depth = 4, 8, 12; min_samples_leaf = 10, 30, 100; balanced | Asylai (B) |
| Random Forest | n_estimators = 100, 200; max_depth = 8, 16, None; min_samples_leaf = 2, 10; max_features = sqrt, 0.5; balanced_subsample | Asylai (B) |
| XGBoost | n_estimators = 150, 300; max_depth = 3, 5, 7; learning_rate = 0.05, 0.1; subsample = 0.8, 1; colsample_bytree = 0.7, 1 | Asylai (B) |

GridSearchCV for LogReg/KNN/DT; RandomizedSearchCV 12 candidates each for RF/XGB; all 3 folds; `scoring='average_precision'`, `verbose=2`, `error_score='raise'`, seed 42 where supported. Pipeline parameter prefix `model__`. Use 2 outer workers and 1 internal model worker to avoid oversubscription. XGB class weight must be calculated in each fit from that fit's y (custom sklearn-compatible wrapper in module or explicit fold loop); save wrapper in `src/`, not a notebook-local class. If grouped splitting is used, pass groups to CV. Use a small smoke run first (2 candidates, 2 folds, separate artifacts, no official test), restore full grid for final run. Avoid promising runtime; measure elapsed times. KNN on 170 dimensions may be slow; PCA comparison is useful.

## 6. Team responsibilities — equal workload

| ID | Task | Owner | Points |
|---|---|---|---:|
| T1 | Problem, research questions, dataset description, source citation | Saniya (A) | 2 |
| T2 | Notebook 01: raw loading, audit, duplicates, split, processed data | Saniya (A) | 3 |
| T3 | Notebook 03 + features.py: imputation, engineered features, feature selection, PCA, stable interfaces | Saniya (A) | 3 |
| T4 | Notebook 04a: baselines, LogReg, KNN, weighting/SMOTE and feature ablations | Saniya (A) | 2 |
| T5 | Notebook 07: development-only robustness and sensitivity | Saniya (A) | 1 |
| | **Total Saniya (A)** | | **11** |
| T6 | New repo setup, config.py, utils.py, requirements, README skeleton, Git conventions | Asylai (B) | 1 |
| T7 | Notebook 02: EDA, missingness, distributions, correlations, statistical tests | Asylai (B) | 3 |
| T8 | Notebook 04b: DT, RF, XGB, tuning, artifact saving | Asylai (B) | 3 |
| T9 | Notebook 05: compare all models, cost thresholds, overfitting, learning curve, final test and CI | Asylai (B) | 2 |
| T10 | Notebook 06: importance/SHAP, errors, RQ answers, limitations/future work | Asylai (B) | 2 |
| | **Total Asylai (B)** | | **11** |

Shared: README finalization, contribution statement, cross-review, full clean run, presentation rehearsal. Asylai can run Saniya's notebooks but must not overwrite Saniya's committed work without agreement (and vice versa). Saniya supports Asylai with the feature interface (`src/features.py`); Asylai supports Saniya with the metrics/cost utility (`src/utils.py`).

### Report (5–8 pages)

Saniya (A): sections 1 problem/RQs, 2 dataset, 3 preprocessing, 5 feature engineering, 6a baselines/LogReg/KNN and imbalance ablations; robustness paragraph. Asylai (B): sections 4 EDA, 6b DT/RF/XGB, 7 evaluation, 8 interpretation, RQ answers and future work. Both: section 9 contribution statement.

### Slides (15)

| Slide | Content | Owner |
|---|---|---|
| 1 | Title/team | Saniya (A) |
| 2 | Problem and research questions | Saniya (A) |
| 3 | Dataset, labels and official split | Saniya (A) |
| 4 | Preprocessing decisions | Saniya (A) |
| 5 | EDA key findings | Asylai (B) |
| 6 | Statistical tests and missingness/correlations | Asylai (B) |
| 7 | Feature engineering, selection, PCA | Saniya (A) |
| 8 | Baselines and imbalance experiments | Saniya (A) |
| 9 | Models and hyperparameter search | Asylai (B) |
| 10 | Validation comparison, overfitting | Asylai (B) |
| 11 | Cost threshold and final test results | Asylai (B) |
| 12 | SHAP/importance and error analysis | Asylai (B) |
| 13 | Answers to RQs | Asylai (B) |
| 14 | Limitations, robustness, future work | Saniya (A), with Asylai (B) input |
| 15 | Contributions | Both (Saniya, Asylai) |

## 7. Schedule and integration checkpoints

Relative days; adjust to actual deadline, not yet supplied.

| Day | Saniya (A) | Asylai (B) | Checkpoint |
|---|---|---|---|
| 1 | Load raw files, implement split/audit | Create new repo, shared config/utils, README | C1: shared contract and split script agreed |
| 2 | features.py, notebook 03 | notebook 02 EDA | C2: both use identical train schema and tested preprocessor |
| 3 | notebook 04a | notebook 04b | C3: smoke tests successful, launch full tuning |
| 4 | Finish ablations, report sections | Finish model tuning, validation comparison | C4: six model artifacts and fixed decision protocol |
| 5 | Development-only robustness, slides | Freeze winner, final test evaluation, interpretation | C5: final metrics and figures saved |
| 6 | Report/slides | Report/slides | C6: complete drafts and citations |
| 7 | Cross-review, clean integration check and rehearsal | Same | C7: submission-ready |

**Exact notebook run order:** 01 → 02 → 03 → 04a → 04b → 05 → 06 → 07. Notebook 07 must use development data, even though it runs after 05. For development runs stop at 04b. Saniya and Asylai should each be able to reproduce all steps locally; only execute official test after final selection is locked.

## 8. Definition of done

- **01 (Saniya (A)):** shape/schema, missingness, duplicate/conflicting label audit, invalid value and outlier analysis, actual development split sizes and class shares, saved Parquet files. No test label exploration.
- **02 (Asylai (B)):** training descriptive summary for every predictor; missingness per feature/row, class distribution; numeric distribution plots (faceted/paged or representative plots plus full tables); correlation overview and top-feature correlations; >=5 useful figures and >=5 numbered conclusions generated from results. Suggested figures: class counts, top-20 missingness, row missing-count by class, top correlated feature distributions by class, correlation heatmap of top 20–30 features, histogram-feature group visualization. Include D17 tests with effect sizes and correction.
- **03 (Saniya (A)):** verified histogram groups, engineered features, leakage-safe transformer, selection report, PCA scree/variance, LogReg ablation comparing raw vs engineered/selected/PCA features. Run preprocessing inside CV; notebook can demonstrate on train only. Preserve same artifacts and feature names.
- **04a (Saniya (A)):** baseline, LR, KNN, search and metrics, weighted/unweighted and SMOTE comparison, separate ablation outputs.
- **04b (Asylai (B)):** DT, RF, XGB pipelines, full search, elapsed time, best params, train/val metrics and predictions, saved artifacts.
- **05 (Asylai (B)):** compare six models at 0.5 and optimal validation thresholds, AP/ROC-AUC/F1/recall/precision/cost, FP/FN, overfitting gap and learning curve; freeze winner, test once; confusion matrix, ROC/PR curves, bootstrap CIs, saved final predictions. Baseline reference all-negative and all-positive costs. Compare cost normalized per 1,000 when split sizes differ.
- **06 (Asylai (B)):** validation permutation importance, SHAP sample (linear/tree explainer if appropriate, model-agnostic fallback with smaller documented sample if KNN), cached test correct/incorrect examples, error patterns by missingness bins, RQ1–4 answers with actual values, limitations, >=3 future improvements. No inferred meanings for anonymized columns.
- **07 (Saniya (A)):** imputation/filter sensitivity and alternative cost ratios on development data; `results/robustness.json`, limitations paragraph. No test retraining or threshold changes.

## 9. Setup and Git workflow (Windows VS Code)

The repository is https://github.com/tttalliu/scania-aps-failure-mining (both members need collaborator access). Keep old Spotify repo as archive. Do not copy old model outputs or dataset files.

```powershell
git clone https://github.com/tttalliu/scania-aps-failure-mining
cd scania-aps-failure-mining
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --user --name scania-aps
code .
```

Download archive from UCI and extract original files to `data/raw/`. Select `scania-aps` kernel in VS Code. Notebook imports should work from repo root or notebooks directory: add project root to sys.path using `Path.cwd()` and checking for `src/config.py` before imports. Never hardcode personal filesystem paths.


**Run development notebooks automatically in PowerShell (from repo root):**

```powershell
$notebooks = @('01_preprocessing_A.ipynb','02_eda_B.ipynb','03_feature_engineering_A.ipynb','04a_models_A.ipynb','04b_models_B.ipynb')
foreach ($nb in $notebooks) {
    if (!(Test-Path "notebooks/$nb")) { throw "Missing $nb" }
    .\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=scania-aps --ExecutePreprocessor.timeout=-1 "notebooks/$nb"
    if ($LASTEXITCODE -ne 0) { throw "Failed: $nb" }
}
```

For final run, after model selection is agreed, execute 05, 06, 07 in order using same command or Run All in VS Code. `--inplace` modifies local notebooks; save outputs and commit only your own intended files. Do not run two expensive training sessions simultaneously.

## 10. Report and defense guidance

1. Problem and objective: improve diagnostic prioritization under asymmetric error costs.
2. Dataset and provenance: official split, 170 numerical predictors, severe imbalance, anonymization.
3. Preprocessing: exact decisions and leakage prevention.
4. EDA: figures and statistical conclusions with actual values.
5. Feature engineering and selection: evidence of utility and PCA tradeoffs.
6. Models: baseline, five models, search and imbalance experiments.
7. Evaluation: validation model selection, threshold, overfitting, frozen test results and uncertainty.
8. Interpretation: important anonymized features, errors, RQ answers, practical limitations.
9. Contributions: accurate account of actual work.

Limitations to discuss: anonymous features prevent physical interpretation; unknown vehicle identity/time prevents prospective and vehicle-level validation; benchmark cost is not a verified real-world financial estimate; rare positives cause uncertainty; no external validation. Future improvements: collect timestamps/vehicle IDs for grouped temporal validation; validate on independent fleets; improve probability calibration and cost scenarios; investigate domain-informed features with engineers. This is an academic benchmark, not an operational safety decision system.

## 11. Rules for coding assistants and team workflow

- Read Sections 3, 4, 6, 8, 12 before editing. Speak in the user's preferred language; code/comments/report/slides English.
- Provide complete runnable files, concise explanations, and exact commands. Explain each model/experiment so students can defend it. Ask only for essential missing context.
- Do not invent statistics, model scores, output cells, or repository status. Distinguish proposed code from executed and verified results.
- Stay within assigned ownership; coordinate interface changes; preserve official split and test protocol. Do not fit transformations or resampling before CV.
- Do not run git add/commit/push/merge on behalf of students; provide commands. Do not overwrite other member's files.
- Record runtime and environment; use visible search progress. Verify on small development-only smoke test before full training; never mix smoke and full results.
- Update Section 12 with actual accomplishments, file paths, errors and next steps at end of session.

## 12. Status and log (update every session)

Legend: [x] done and verified, [~] done by one member / awaiting review or follow-up, [ ] not started.

- [x] Dataset chosen: APS Failure at Scania Trucks; published facts and benchmark cost checked against UCI.
- [x] Shared plan prepared; repo: https://github.com/tttalliu/scania-aps-failure-mining (branches `saniya`, `next-member`).
- [ ] Team approves methodology (not recorded).
- [~] T6 repo/shared modules (Asylai, B): skeleton, `.gitignore`, `requirements.txt`, `src/config.py`, `src/utils.py` (verbatim from sections 5.1/5.2), README, CONTRIBUTIONS prepared by Saniya on 2026-12-07 so Asylai can start; Asylai to review and take ownership. On origin there is still only `main` (Initial commit); nothing from Asylai yet.
- [x] Original data downloaded by Saniya from UCI into `data/raw/` (git-ignored).
- [x] T2 notebook 01 (Saniya): **run on real data**, 16 s, no errors.
- [x] T3 notebook 03 + `src/features.py` (Saniya): **run on real data**, 811 s, no errors.
- [x] T4 notebook 04a (Saniya): **run on real data**, 501 s, no errors; primary artifacts `dummy`, `logreg`, `knn` written and contract-checked.
- [x] T5 notebook 07 (Saniya): **run on real data**, 325 s, no errors (cost table has only Saniya's three models until Asylai's models exist; re-run then).
- [ ] T7 notebook 02, T8 notebook 04b, T9 notebook 05, T10 notebook 06 (Asylai).
- [ ] Report, slides, final README results, clean reproduction, cross-review, rehearsal.

**Session log 2026-12-07 (Saniya, branch `saniya`).** Data downloaded; notebooks 01, 03, 04a, 07 executed end-to-end (smoke with `APS_SMOKE=1` first, then full). Environment used for the run: cloud workspace, Python 3.13.18, scikit-learn 1.9.1, imbalanced-learn 0.14.2, pandas 3.0.5, numpy 2.5.3, scipy 1.18.1, 2 CPU cores (NOT the Python 3.11 / venv of the plan; the same code on Saniya's own 3.11 environment has not been run). Run times (seconds, 2 cores): 01: 16; 03: 811; 04a: 501; 07: 325 (smoke: 03: 92, 04a: 23, 07: 27). Executed copies with outputs are in `Final2/executed_notebooks/` (outside the repo); notebooks in the repo have no outputs. Test labels were not read or printed by any notebook; the official test file is only loaded in notebook 01 (shape, schema, predictor hashes).

**Bugs found on real data and fixed (Saniya's files only).**
1. `src/features.py`: sklearn `RobustScaler` leaves scale = 1 for columns with IQR = 0 (46 of 170 raw columns; 217 of 353 after imputation + indicators), so those columns stayed on their raw scale. Replaced by `RobustScalerFallback` (IQR, then 5-95 % range, then std, then 1).
2. Even after fix 1, LogReg on the heavy-tailed counters (skew up to ~240) did not converge and was near chance (CV ROC-AUC ~0.66), and PCA(95 %) collapsed to 1 component. Adding `signed_log1p` before scaling fixes this (see results). Notebook 03 now compares both variants; `PRE_KW` in 04a (and the baseline in 07) now uses `signed_log1p=True`. **This deviates from plan decision D6 (no log transform by default) and must be confirmed with Asylai** (trees are unaffected by a monotone transform; `get_preprocessor` still defaults to `signed_log1p=False`).
3. Notebook 07 now takes its baseline preprocessing from 04a's saved settings instead of hard-coding it.
Also: the 04a SMOTE variant needed the preprocessor steps flattened into the imblearn pipeline (imblearn rejects a nested Pipeline).

**Real audit numbers (notebook 01, `results/data_audit.json`).** Train 60,000 x 170 predictors (59,000 neg / 1,000 pos = 1.6667 %), test 16,000 rows (labels not inspected); matches published sizes. Missing: 8.33 % of all values; 169 of 170 columns have missing values; 8 columns > 50 %, 7 columns > 70 % (ab_000, bn_000, bo_000, bp_000, bq_000, br_000, cr_000 are dropped by the 70 % filter), none > 90 %; 1 constant column (cd_000); 591 rows without any missing value; max 168 missing per row. No negative or infinite values. Duplicates: 0 duplicate predictor rows, 0 conflicting labels; 0 test rows match a training row exactly -> plain stratified 80/20 split (seed 42): train 48,000 (800 pos, 1.6667 %), val 12,000 (200 pos, 1.6667 %). 46 columns have IQR = 0; 59 columns have > 10 % of observed values outside the 1.5 IQR fences. 34.8 % of observed values are exactly zero.
**Histogram groups (notebook 03).** Detected from header names: ag, ay, az, ba, cn, cs, ee, 10 bins each (7 groups, matches the "7 histogram variables" in the UCI description). No negative bins; about 98.9 % of rows have all bins observed. The seven group sums (`*_hist_sum`) are identical for at least 75 % of complete rows (they appear to be near-duplicates). After filtering: 186 columns before the filter (170 raw + 16 engineered) -> 178 kept (7 dropped for > 70 % missing, 1 constant) -> 353 after imputation with missing indicators; 173 candidates remain after pruning pairs with |r| >= 0.95.

**Development results (validation split of 12,000 rows with 200 positives; NOT final, test not used; thresholds tuned on the same validation rows are optimistic).**
- Reference costs (val): all-negative 100,000 (8,333.3 per 1,000); all-positive 118,000 (9,833.3 per 1,000).
- Primary `logreg` (unweighted, C=1, signed log1p): best CV AP 0.829, val AP 0.824, val ROC-AUC 0.993; cost at 0.5 = 31,280; at the val-optimal threshold 0.0184: FN 8, FP 447, cost 8,470 (705.8 per 1,000). Train AP 0.880 vs val AP 0.824 (gap 0.056 > the 0.05 heuristic flag in D14).
- `logreg_balanced`: val AP 0.777, cost at optimal threshold 8,860; `logreg_smote`: val AP 0.779, 9,500. Primary choice rule (higher CV AP) picked unweighted.
- Primary `knn` (k=51, distance weights; k=51 is at the edge of the grid): CV AP 0.722, val AP 0.741, cost at optimal threshold 10,840 (903.3 per 1,000), cost at 0.5 = 57,600; train AP 1.0 (in-sample). KNN raw / PCA ablations: val AP 0.737 / 0.725.
- Dummy: val AP 0.0167 (prevalence), cost = all-negative reference.
- Feature ablation (LogReg, C=0.1, grouped 3-fold CV AP on train): without log1p 0.404 (raw) / 0.400 (engineered), with 4 convergence warnings; with signed log1p 0.813 / 0.813. Engineered features gave no measurable gain in this ablation. PCA(95 %): 1 component (without log1p) vs 21 components (with log1p, CV AP 0.658). Top-k MI (k = 20 / 50 / 100, with log1p): CV AP 0.475 / 0.560 / 0.746, below the full feature set. Among the top 20 features by MI only one is engineered (`cs_hist_sum`) and none is a missing indicator.
- Robustness (07, LogReg): mean / zero imputation changes val AP by -0.001 / -0.002; dropping missing indicators -0.015; filter at 50 % -0.003; filter at 90 % or no filter +0.001 (identical because no column exceeds 90 %); turning log1p off -0.434. Cost scenarios (FN penalty 250 / 500 / 1000), cost per 1,000 at independently tuned val thresholds: logreg 518.3 / 705.8 / 1,027.5, knn 661.7 / 903.3 / 1,278.3, dummy 4,166.7 / 8,333.3 / 9,833.3; logreg is the lowest of the three at every penalty. Cross-fitted LogReg thresholds (chosen on out-of-fold train predictions): val cost per 1,000 = 549.2 / 806.6 / 1,104.2 versus 518.3 / 705.8 / 1,027.5 when tuned on val.
- Interpretation is limited: single split, 200 validation positives, anonymised features.

**Known caveats.** SMOTE interpolates binary missing-indicator columns. KNN train metrics are in-sample. 04a/07 print a harmless joblib "worker stopped" UserWarning; 07 prints ConvergenceWarnings only for the deliberately worse no-log1p variant. Notebooks 03/04a/07 were run in a Python 3.13 workspace, not the plan's 3.11.

**Decisions pending for Saniya and Asylai.** (1) Confirm `signed_log1p=True` as the shared preprocessing (`PRE_KW`) for all six models (deviation from D6). (2) Whether engineered features / PCA stay in the main pipeline given the ablation. (3) Merge procedure into `main`. (4) Keep `get_preprocessor` default `signed_log1p=False` or switch it.

**Next steps.** Asylai: review shared files, notebooks 02, 04b (using the agreed `PRE_KW`), 05, 06. Saniya: re-run 07 after Asylai's models exist; report sections and slides; `requirements-lock.txt` from a clean environment. Never read test labels before notebook 05.

**Open questions:** deadline, Asylai's status, results on Python 3.11, merge procedure.

## 13. Prompt for continuing work

> I am Saniya (Member A) / Asylai (Member B). Read this PROJECT_CONTEXT.md and the course assignment. Check the actual repository and status log; tell me what is complete and what is next. Implement my assigned files with reproducible code, explain how to run and verify them, and do not fabricate results. Preserve our shared interfaces and official test protocol. Saniya (Member A) works on branch `saniya`; Asylai (Member B) works on branch `next-member`. Update Section 12 at the end.