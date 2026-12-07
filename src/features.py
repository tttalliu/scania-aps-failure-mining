"""Feature engineering and leakage-safe preprocessing (Member A).

Public interface (see PROJECT_CONTEXT.md, section 4):

    build_features(X)                      -> DataFrame (stateless)
    get_preprocessor(kind, engineered=True, selection=False, pca=False, ...)
                                           -> sklearn Pipeline (fit only inside model pipelines)

Everything that learns from data (column filter, imputer, scaler, MI selector, PCA)
is a fitted step, so it is fitted on training folds only when used inside a model
pipeline / CV. All custom classes live in this module so that joblib can reload them.

This module deliberately has no dependency on src.config so the interface can be
tested before the shared config exists.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

RANDOM_STATE = 42

# Names of engineered columns (histogram ones are f"{prefix}_hist_sum" / "_hist_entropy").
ENGINEERED_BASE = ["missing_count", "zero_fraction"]
_HIST_SUFFIXES = ("hist_sum", "hist_entropy")
_COL_RE = re.compile(r"^([A-Za-z]+)_(\d+)$")


# --------------------------------------------------------------------------- #
# Histogram groups
# --------------------------------------------------------------------------- #
def detect_histogram_groups(columns, min_bins: int = 10) -> Dict[str, List[str]]:
    """Find column groups that look like histogram bins from the *header names*.

    A group is a prefix `xx` whose columns are `xx_000, xx_001, ..., xx_{k-1}` with
    consecutive integer suffixes starting at 0 and k >= min_bins. This is only a
    structural guess from the headers; the caller must verify the result against
    the original description (notebook 03 prints it). No sensor meaning is implied.
    """
    by_prefix: Dict[str, Dict[int, str]] = {}
    for c in columns:
        m = _COL_RE.match(str(c))
        if m:
            by_prefix.setdefault(m.group(1), {})[int(m.group(2))] = c
    groups: Dict[str, List[str]] = {}
    for prefix, idx_map in by_prefix.items():
        idx = sorted(idx_map)
        if len(idx) >= min_bins and idx == list(range(len(idx))):
            groups[prefix] = [idx_map[i] for i in idx]
    return groups


def engineered_feature_names(hist_groups: Dict[str, List[str]]) -> List[str]:
    names = list(ENGINEERED_BASE)
    for prefix in hist_groups:
        names += [f"{prefix}_{s}" for s in _HIST_SUFFIXES]
    return names


# --------------------------------------------------------------------------- #
# Stateless feature construction
# --------------------------------------------------------------------------- #
def _hist_features(block: np.ndarray):
    """Sum and normalised Shannon entropy per row for one histogram group.

    Rows with any missing bin or any negative bin -> NaN for both features.
    Rows whose bins sum to zero -> sum = 0, entropy = NaN (undefined).
    Entropy is divided by log(n_bins) so it lies in [0, 1].
    """
    k = block.shape[1]
    complete = ~np.isnan(block).any(axis=1) & ~(block < 0).any(axis=1)
    total = np.full(block.shape[0], np.nan)
    ent = np.full(block.shape[0], np.nan)
    b = block[complete]
    s = b.sum(axis=1)
    total[complete] = s
    pos = s > 0
    e = np.full(b.shape[0], np.nan)
    if pos.any():
        p = b[pos] / s[pos, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = np.where(p > 0, p * np.log(p), 0.0)
        e[pos] = -terms.sum(axis=1) / np.log(k)
    ent[complete] = e
    return total, ent


def build_features(X: pd.DataFrame, hist_groups: Optional[Dict[str, List[str]]] = None) -> pd.DataFrame:
    """Return X plus engineered columns (stateless; DataFrame in/out).

    Engineered columns (decision D7):
      missing_count  - number of missing raw predictors in the row
      zero_fraction  - share of exactly-zero values among *observed* raw predictors
                       (NaN if the row has no observed value)
      <prefix>_hist_sum, <prefix>_hist_entropy - per verified histogram group
    Missing fraction is not added (redundant with missing_count).

    `hist_groups=None` -> groups detected from X's column names.
    X must contain raw predictors only (no target / row_id / group_id).
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError("build_features expects a pandas DataFrame")
    if hist_groups is None:
        hist_groups = detect_histogram_groups(X.columns)
    new_names = engineered_feature_names(hist_groups)
    clash = [c for c in new_names if c in X.columns]
    if clash:
        raise ValueError(f"engineered columns already present (applied twice?): {clash[:5]}")
    for cols in hist_groups.values():
        missing_cols = [c for c in cols if c not in X.columns]
        if missing_cols:
            raise ValueError(f"histogram columns not in X: {missing_cols[:5]}")

    vals = X.to_numpy(dtype=float)
    nan_mask = np.isnan(vals)
    n_obs = (~nan_mask).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        zero_frac = np.where(n_obs > 0, (vals == 0).sum(axis=1) / np.where(n_obs > 0, n_obs, 1), np.nan)
    new = {"missing_count": nan_mask.sum(axis=1).astype(float), "zero_fraction": zero_frac}
    for prefix, cols in hist_groups.items():
        s, e = _hist_features(X[cols].to_numpy(dtype=float))
        new[f"{prefix}_hist_sum"] = s
        new[f"{prefix}_hist_entropy"] = e
    return pd.concat([X, pd.DataFrame(new, index=X.index)], axis=1)


# --------------------------------------------------------------------------- #
# Custom sklearn transformers (DataFrame in / DataFrame out, names preserved)
# --------------------------------------------------------------------------- #
def _as_frame(X, names=None):
    if isinstance(X, pd.DataFrame):
        return X
    cols = names if names is not None else [f"x{i}" for i in range(X.shape[1])]
    return pd.DataFrame(X, columns=cols)


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Fit-time: remember the histogram groups found in the training columns.
    Transform: build_features with those groups (stateless afterwards)."""

    def __init__(self, min_bins: int = 10):
        self.min_bins = min_bins

    def fit(self, X, y=None):
        X = _as_frame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.hist_groups_ = detect_histogram_groups(X.columns, self.min_bins)
        self.engineered_names_ = engineered_feature_names(self.hist_groups_)
        return self

    def transform(self, X):
        X = _as_frame(X, self.feature_names_in_)
        return build_features(X[list(self.feature_names_in_)], self.hist_groups_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(list(self.feature_names_in_) + self.engineered_names_, dtype=object)


class ColumnFilter(BaseEstimator, TransformerMixin):
    """Drop (a) columns whose missing share exceeds `max_missing` and (b) constant
    columns (<=1 distinct observed value). Both decided on the data seen in fit().
    max_missing=None disables the missingness filter (ablation)."""

    def __init__(self, max_missing: Optional[float] = 0.70, drop_constant: bool = True):
        self.max_missing = max_missing
        self.drop_constant = drop_constant

    def fit(self, X, y=None):
        X = _as_frame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        miss = X.isna().mean()
        nun = X.nunique(dropna=True)
        too_missing = (miss > self.max_missing) if self.max_missing is not None else pd.Series(False, index=X.columns)
        const = (nun <= 1) if self.drop_constant else pd.Series(False, index=X.columns)
        self.dropped_missing_ = list(X.columns[too_missing.to_numpy()])
        self.dropped_constant_ = [c for c in X.columns[const.to_numpy()] if c not in self.dropped_missing_]
        drop = set(self.dropped_missing_) | set(self.dropped_constant_)
        self.kept_ = [c for c in X.columns if c not in drop]
        return self

    def transform(self, X):
        return _as_frame(X, self.feature_names_in_)[self.kept_]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.kept_, dtype=object)


class MISelector(BaseEstimator, TransformerMixin):
    """Train-only supervised selection: optional pruning of highly correlated pairs
    (keeping the one with the higher mutual information), then top-k by MI.

    Input must be a complete (imputed) numeric frame. After fit, `scores_` holds the
    MI of every candidate that survived pruning, sorted descending, and
    `selected_` is its first k names. k=None keeps everything that survived pruning.
    """

    def __init__(self, k: Optional[int] = 50, corr_threshold: Optional[float] = None,
                 n_neighbors: int = 3, random_state: int = RANDOM_STATE, n_jobs: int = 1):
        self.k = k
        self.corr_threshold = corr_threshold
        self.n_neighbors = n_neighbors
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y):
        X = _as_frame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        mi = mutual_info_classif(X.to_numpy(dtype=float), np.asarray(y), n_neighbors=self.n_neighbors,
                                 random_state=self.random_state, n_jobs=self.n_jobs)
        mi = pd.Series(mi, index=X.columns)
        self.mi_all_ = mi.sort_values(ascending=False)
        self.pruned_by_corr_ = []
        keep = list(self.mi_all_.index)
        if self.corr_threshold is not None:
            corr = np.abs(np.nan_to_num(np.corrcoef(X[keep].to_numpy(dtype=float), rowvar=False)))
            kept: List[int] = []
            for i in range(len(keep)):  # keep is ordered by MI desc: higher-MI column wins
                if all(corr[i, j] < self.corr_threshold for j in kept):
                    kept.append(i)
                else:
                    self.pruned_by_corr_.append(keep[i])
            keep = [keep[i] for i in kept]
        self.scores_ = self.mi_all_[keep]
        self.selected_ = list(self.scores_.index if self.k is None else self.scores_.index[: self.k])
        return self

    def transform(self, X):
        return _as_frame(X, self.feature_names_in_)[self.selected_]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.selected_, dtype=object)


class RobustScalerFallback(BaseEstimator, TransformerMixin):
    """Robust scaling that also scales columns whose IQR is zero.

    centre = median; scale = IQR (q75-q25). sklearn's RobustScaler leaves scale = 1 when IQR = 0,
    which on APS-like counters (many mostly-zero columns) leaves them on their raw scale. Here a
    zero IQR falls back to the 5-95 % range, then to the standard deviation, then to 1
    (constant column). All statistics come from the data seen in fit().
    """

    def fit(self, X, y=None):
        X = _as_frame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        a = X.to_numpy(dtype=float)
        q05, q25, q50, q75, q95 = np.nanpercentile(a, [5, 25, 50, 75, 95], axis=0)
        scale = q75 - q25
        scale = np.where(scale > 0, scale, q95 - q05)
        scale = np.where(scale > 0, scale, np.nanstd(a, axis=0))
        self.center_ = q50
        self.scale_ = np.where(scale > 0, scale, 1.0)
        self.n_fallback_ = int(((q75 - q25) <= 0).sum())
        return self

    def transform(self, X):
        X = _as_frame(X, self.feature_names_in_)
        return pd.DataFrame((X.to_numpy(dtype=float) - self.center_) / self.scale_,
                            columns=self.feature_names_in_, index=X.index)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_in_, dtype=object)


def _signed_log1p(a):
    return np.sign(a) * np.log1p(np.abs(a))


# --------------------------------------------------------------------------- #
# Preprocessor factory
# --------------------------------------------------------------------------- #
def get_preprocessor(kind: str, engineered: bool = True, selection: bool = False, pca: bool = False,
                     *, max_missing: Optional[float] = 0.70, missing_indicators: bool = True,
                     imputer_strategy: str = "median", signed_log1p: bool = False,
                     selection_k: Optional[int] = 50, corr_threshold: Optional[float] = None,
                     pca_variance: float = 0.95, n_jobs: int = 1,
                     random_state: int = RANDOM_STATE) -> Pipeline:
    """Unfitted preprocessing pipeline; fit it only inside a model pipeline / CV fold.

    kind: 'linear' (robust scaling; for LogReg / KNN) or 'tree' (no scaling).
    Steps: engineer -> filter -> impute(+missing indicators) -> [signed log1p]
           -> [robust scale if linear] -> [MI selection] -> [PCA, linear only].
    Output is a DataFrame with preserved feature names (PCA output: pca0, pca1, ...).

    imputer_strategy: 'median' (default, D5), 'mean' or 'zero' (constant 0) - for notebook 07.
    max_missing: None disables the missingness filter (D5 ablation).
    """
    if kind not in ("linear", "tree"):
        raise ValueError("kind must be 'linear' or 'tree'")
    if pca and kind != "linear":
        raise ValueError("PCA is only offered for kind='linear' (D8)")
    if imputer_strategy not in ("median", "mean", "zero"):
        raise ValueError("imputer_strategy must be 'median', 'mean' or 'zero'")

    steps = []
    if engineered:
        steps.append(("engineer", FeatureEngineer()))
    steps.append(("filter", ColumnFilter(max_missing=max_missing)))
    if imputer_strategy == "zero":
        imp = SimpleImputer(strategy="constant", fill_value=0.0, add_indicator=missing_indicators)
    else:
        imp = SimpleImputer(strategy=imputer_strategy, add_indicator=missing_indicators)
    imp.set_output(transform="pandas")
    steps.append(("impute", imp))
    if signed_log1p:
        steps.append(("log1p", FunctionTransformer(_signed_log1p, feature_names_out="one-to-one").set_output(transform="pandas")))
    if kind == "linear":
        steps.append(("scale", RobustScalerFallback()))
    if selection:
        steps.append(("select", MISelector(k=selection_k, corr_threshold=corr_threshold,
                                           random_state=random_state, n_jobs=n_jobs)))
    if pca:
        steps.append(("pca", PCA(n_components=pca_variance, svd_solver="full",
                                 random_state=random_state).set_output(transform="pandas")))
    return Pipeline(steps)
