import numpy as np
from sklearn.base import clone
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold


def get_metrics(y_true, y_pred, average="macro"):
    return {
        "f1": f1_score(y_true, y_pred, average=average),
        "precision": precision_score(y_true, y_pred, average=average, zero_division=0),
        "recall": recall_score(y_true, y_pred, average=average),
    }


def cv_metrics(clf, X, y, n_splits=5, seed=42):
    """Mean and std of metrics over stratified CV folds (train part only)."""
    rows = []
    for tr, va in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X, y):
        m = clone(clf).fit(X[tr], y[tr])
        rows.append(get_metrics(y[va], m.predict(X[va])))
    return {k: (np.mean([r[k] for r in rows]), np.std([r[k] for r in rows])) for k in rows[0]}


def bootstrap_ci(y_true, y_pred, n_boot=1000, seed=42):
    """95% bootstrap confidence interval of the macro metrics on the test set."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    rows = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        rows.append(get_metrics(y_true[idx], y_pred[idx]))
    return {k: tuple(np.percentile([r[k] for r in rows], [2.5, 97.5])) for k in rows[0]}
