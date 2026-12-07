import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss


def ks_stat(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def summarize(y, p):
    auc = roc_auc_score(y, p)
    return {"auc": float(auc), "gini": float(2 * auc - 1),
            "ks": ks_stat(y, p), "brier": float(brier_score_loss(y, p))}


def psi(expected, actual, bins=10):
    """Population Stability Index. <0.1 stable, 0.1-0.25 moderate shift, >0.25 retrain."""
    expected, actual = np.asarray(expected), np.asarray(actual)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))
