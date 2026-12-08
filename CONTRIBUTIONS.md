# Contributions

Data Mining final project: *Machine Learning for Air Pressure System Failure Detection in Scania Trucks*.
Team: **AirSense** - **Saniya (Member A)** and **Asylai (Member B)**.

This file records what each member has **actually done**. It is a living document and must be updated by each member as work is completed; entries are marked honestly:

- **Done** – finished and verified on real data.
- **Code written** – code exists in the repo but has not been run on the real dataset (so no result is claimed).
- **Not started**.

Last updated: 2026-12-08 (after merging `saniya` + `next-i` and running the full pipeline 01-07 end-to-end on real data).

## Saniya (Member A)

| ID | Task | Status |
|---|---|---|
| T1 | Problem, research questions, dataset description, source citation | Drafted in `README.md`; full write-up is report section 1 (**done**, `report/Final_Report.docx`) |
| T2 | Notebook 01: raw loading, audit, duplicates, split, processed data | **Done**: run on real data, no errors (16 s); audit and split saved in `results/` |
| T3 | Notebook 03 + `src/features.py`: engineered features, selection, PCA, stable interfaces | **Done**: run on real data, no errors (811 s); two preprocessing bugs found and fixed (scaler with zero IQR, need for signed log1p); the log1p default needs agreement with Asylai |
| T4 | Notebook 04a: baselines, LogReg, KNN, weighting/SMOTE, feature ablations | **Done**: run on real data, no errors (501 s); artifacts `dummy`, `logreg`, `knn` pass the contract check |
| T5 | Notebook 07: development-only robustness and sensitivity | **Done**: re-run on the merged tree with Asylai's models present (350 s) |
| - | Report sections 1, 2, 3, 5, 6a, robustness paragraph | **Done** (`report/Final_Report.docx`, 2026-12-08) |
| - | Slides 1-4, 7, 8, 14 | Not started |

## Asylai (Member B)

| ID | Task | Status |
|---|---|---|
| T6 | Repo setup, `src/config.py`, `src/utils.py`, requirements, README skeleton, Git conventions | Starter files prepared by Saniya on 2026-12-07; Asylai kept `config.py`/`utils.py` unchanged and added `src/weighted_xgb.py` (T8). Counts as adopted. |
| T7 | Notebook 02: EDA, missingness, distributions, correlations, statistical tests | **Done**: run on real data, no errors (28 s); >=5 figures, >=5 conclusions, Mann-Whitney/chi-square/Fisher tests with FDR correction (`results/eda_tests.csv`) |
| T8 | Notebook 04b: Decision Tree, Random Forest, XGBoost, tuning, artifacts | **Done**: run on real data, no errors (1736 s); artifacts contract-checked. DT grid is exhaustive (9/9); RF and XGB use `RandomizedSearchCV` (12 of 24/32 combinations) — a deliberate, time-driven limit, recorded as-is, not re-run |
| T9 | Notebook 05: comparison, cost thresholds, overfitting, learning curve, final test and CIs | **Done**: run on real data, no errors (62 s); winner random_forest, official test run once (AP 0.893, cost 12,350), bootstrap CIs, row-overlap check = 0 |
| T10 | Notebook 06: importance/SHAP, errors, RQ answers, limitations/future work | **Done**: run on real data, no errors (65 s); permutation importance + SHAP + error-by-missingness done. RQ2/RQ3 answers now use real numbers from Saniya's 04a ablations (2026-12-08); only that cell was edited, re-run verified no errors and 05's test artifacts unchanged |
| - | Report sections 4, 6b, 7, 8, RQ answers, future work | **Done** (`report/Final_Report.docx`, written by Saniya from Asylai's notebooks - Asylai to review) |
| - | Slides 5, 6, 9-13 | Not started |

## Shared work

| Item | Status |
|---|---|
| Merge `saniya` + `origin/main` + `origin/next-i` | **Done** (2026-12-08), no conflicts |
| Full pipeline 01-07 on the merged tree, real data | **Done** (2026-12-08): all 8 notebooks ran with no errors, contract passed, no leakage |
| Finalise `README.md` (setup, run order, results summary) | **Done**; slides still pending |
| Contribution statement (report section 9 and this file) | **Done**: this file updated with real statuses; report section 9 written in `report/Final_Report.docx` |
| Cross-review of each other's notebooks and code | Not started |
| Full clean run from a fresh clone, Python 3.11 | Not started (this run used Python 3.13 in a cloud workspace) |
| Presentation rehearsal and slide 15 (contributions) | Not started |

## Notes

- All notebooks were executed in a Python 3.13 workspace (cloud container, 2 cores), not the plan's Python 3.11; a Python 3.11 run has not been done yet.
- Signed log1p is resolved: `signed_log1p=True` for LogReg/KNN (04a), default `False` for the tree models in 04b (invariant to monotone transforms) — see README section 3.
- Statuses must be changed only when the work has really been done (and, for results, only after it ran on the real data). Do not list a task as done before it is.
