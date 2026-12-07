# Contributions

Data Mining final project: *Machine Learning for Air Pressure System Failure Detection in Scania Trucks*.
Team: **Saniya (Member A)** and **Asylai (Member B)**.

This file records what each member has **actually done**. It is a living document and must be updated by each member as work is completed; entries are marked honestly:

- **Done** – finished and verified on real data.
- **Code written** – code exists in the repo but has not been run on the real dataset (so no result is claimed).
- **Not started**.

Last updated: 2026-12-07 (after the first real-data run of Saniya's notebooks). Planned split: 11 points each.

## Saniya (Member A) — 11 points

| ID | Task | Pts | Status |
|---|---|---:|---|
| T1 | Problem, research questions, dataset description, source citation | 2 | Drafted in `README.md` / `PROJECT_CONTEXT.md`; report section **not started** |
| T2 | Notebook 01: raw loading, audit, duplicates, split, processed data | 3 | **Done**: run on real data, no errors (16 s); audit and split saved in `results/` |
| T3 | Notebook 03 + `src/features.py`: engineered features, selection, PCA, stable interfaces | 3 | **Done**: run on real data, no errors (811 s); two preprocessing bugs found and fixed (scaler with zero IQR, need for signed log1p); the log1p default needs agreement with Asylai |
| T4 | Notebook 04a: baselines, LogReg, KNN, weighting/SMOTE, feature ablations | 2 | **Done**: run on real data, no errors (501 s); artifacts `dummy`, `logreg`, `knn` pass the contract check |
| T5 | Notebook 07: development-only robustness and sensitivity | 1 | **Done** on Saniya's models (325 s); re-run needed once Asylai's models exist |
| — | Report sections (1, 2, 3, 5, 6a, robustness paragraph) and slides 1–4, 7, 8, 14 | — | Not started (results to write from `PROJECT_CONTEXT.md` section 12 and `results/`) |

## Asylai (Member B) — 11 points

| ID | Task | Pts | Status |
|---|---|---:|---|
| T6 | Repo setup, `src/config.py`, `src/utils.py`, requirements, README skeleton, Git conventions | 1 | Starter files (verbatim from the plan: `config.py`, `utils.py`, `requirements.txt`, `.gitignore`, folder structure, README, this file) were **prepared by Saniya on 2026-12-07** so the project could start. Asylai to review, adjust and confirm. |
| T7 | Notebook 02: EDA, missingness, distributions, correlations, statistical tests | 3 | Not started |
| T8 | Notebook 04b: Decision Tree, Random Forest, XGBoost, tuning, artifacts | 3 | Not started |
| T9 | Notebook 05: comparison, cost thresholds, overfitting, learning curve, final test and CIs | 2 | Not started |
| T10 | Notebook 06: importance/SHAP, errors, RQ answers, limitations/future work | 2 | Not started |
| — | Report sections (4, 6b, 7, 8, RQ answers, future work) and slides 5, 6, 9–13 | — | Not started |

## Shared work

| Item | Status |
|---|---|
| Finalise `README.md` (setup, run order, results summary) | Draft exists; results part intentionally empty until notebooks are run |
| Contribution statement (report section 9 and this file) | Draft exists; to be completed by both |
| Cross-review of each other's notebooks and code | Not started |
| Full clean run from a fresh clone | Not started |
| Presentation rehearsal and slide 15 (contributions) | Not started |

## Notes

- Saniya's notebooks were executed in a Python 3.13 workspace, not the plan's Python 3.11; results are development (validation) results only, the official test set has not been used.
- Because T6 starter files were written from the plan by Saniya, the final statement should say who actually did T6 once Asylai has reviewed and adopted or changed them.
- Statuses must be changed only when the work has really been done (and, for results, only after it ran on the real data). Do not list a task as done before it is.
