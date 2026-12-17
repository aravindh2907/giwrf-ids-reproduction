"""Metrics (paper Eqs. 26-29 plus F1, Eq. 14)."""
from __future__ import annotations
import numpy as np


def binary_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    n = tp + tn + fp + fn
    acc = (tp + tn) / n if n else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return dict(accuracy=acc, precision=prec, recall=rec, f1=f1, fpr=fpr, tp=tp, tn=tn, fp=fp, fn=fn)


def per_class_detection(categories, y_pred) -> list[dict]:
    """Detection rate per category: for attack categories the share predicted 'attack';
    for the normal category the share predicted 'normal' (specificity)."""
    cats = np.asarray(categories).astype(str)
    y_pred = np.asarray(y_pred).astype(int)
    out = []
    for c in sorted(set(cats)):
        m = cats == c
        normal = c.lower() in ("normal", "benign", "0")
        rate = float((y_pred[m] == 0).mean()) if normal else float((y_pred[m] == 1).mean())
        out.append(dict(category=c, n=int(m.sum()), rate=rate, kind="specificity" if normal else "detection_rate"))
    return out


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def mean_pairwise_jaccard(sets) -> tuple[float, float]:
    sets = [set(s) for s in sets]
    vals = [jaccard(sets[i], sets[j]) for i in range(len(sets)) for j in range(i + 1, len(sets))]
    if not vals:
        return float("nan"), float("nan")
    return float(np.mean(vals)), float(np.std(vals))
