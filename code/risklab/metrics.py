"""指标：混淆矩阵、召回/精确、AUC、KS、ECE、Brier、Kappa、代价敏感阈值。"""
from __future__ import annotations

import numpy as np


def confusion(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def compute_metrics(y_true, y_score, threshold: float = 0.5) -> dict:
    """返回 recall/fpr/precision/f1/accuracy 及混淆矩阵。"""
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    c = confusion(y_true, y_pred)
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    recall = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    acc = (tp + tn) / max(1, len(y_true))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "recall": recall,
            "fpr": fpr, "precision": precision, "f1": f1, "accuracy": acc}


def roc_auc(y_true, y_score) -> float:
    """调用 sklearn.metrics.roc_auc_score 计算 AUC（教学环境依赖 scikit-learn）。"""
    from sklearn.metrics import roc_auc_score
    y_true = np.asarray(y_true).astype(int)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def ks_stat(y_true, y_score) -> float:
    y_true = np.asarray(y_true).astype(int)
    s = np.asarray(y_score, dtype=float)
    pos = np.sort(s[y_true == 1])
    neg = np.sort(s[y_true == 0])
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    grid = np.unique(s)
    tpr = np.searchsorted(pos, grid, side="right") / len(pos)
    fpr = np.searchsorted(neg, grid, side="right") / len(neg)
    return float(np.max(np.abs(tpr - fpr)))


def ece(y_true, y_prob, n_bins: int = 10) -> float:
    """期望校准误差。"""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0, 1)
    bins = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for i in range(n_bins):
        m = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= 1)
        if m.sum() == 0:
            continue
        total += m.mean() * abs(y_true[m].mean() - y_prob[m].mean())
    return float(total)


def brier(y_true, y_prob) -> float:
    y_true = np.asarray(y_true).astype(float)
    y_prob = np.asarray(y_prob, dtype=float)
    return float(np.mean((y_prob - y_true) ** 2))


def cohen_kappa(labels_a, labels_b) -> float:
    a = np.asarray(labels_a)
    b = np.asarray(labels_b)
    cats = sorted(set(a.tolist()) | set(b.tolist()))
    n = len(a)
    po = float((a == b).mean())
    pe = sum((a == c).mean() * (b == c).mean() for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def threshold_cost_sensitive(cost_fp: float, cost_fn: float) -> float:
    """代价最优阈值 t* = C_FP/(C_FP+C_FN)。"""
    return cost_fp / (cost_fp + cost_fn)


def sweep_thresholds(y_true, y_score, thresholds=None) -> list[dict]:
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.95, 19)
    out = []
    for t in thresholds:
        m = compute_metrics(y_true, y_score, float(t))
        out.append({"threshold": float(t), **m})
    return out

def noisy_or(probs) -> float:
    """噪声 OR：多个独立风险信号的合成概率 1−Π(1−p_i)。"""
    arr = np.asarray(probs, dtype=float)
    if arr.size == 0:
        return 0.0
    return float(1.0 - np.prod(1.0 - np.clip(arr, 0.0, 1.0)))

