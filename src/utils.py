# NOTE: starter version taken verbatim from PROJECT_CONTEXT.md (section 5.2), added by Saniya (Member A)
# so the repo is ready to start. This file belongs to Asylai (Member B, task T6); she may change it freely.
# Interface changes should be announced to Saniya because her notebooks import it.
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
