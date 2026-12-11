"""Métricas y calibración de umbrales compartidas por train_probe, fit_fusion y evaluate."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score


def auc_per_class(y: np.ndarray, p: np.ndarray) -> list[float | None]:
    out = []
    for j in range(y.shape[1]):
        yj = y[:, j]
        out.append(float(roc_auc_score(yj, p[:, j])) if 0 < yj.sum() < len(yj) else None)
    return out


def auc_macro(y: np.ndarray, p: np.ndarray) -> float:
    vals = [a for a in auc_per_class(y, p) if a is not None]
    return float(np.mean(vals)) if vals else float("nan")


def best_f1_threshold(yj: np.ndarray, pj: np.ndarray, lo: float = 0.02, hi: float = 0.98) -> tuple[float, float]:
    """Umbral que maximiza F1 (rejilla sobre los cuantiles de las probabilidades)."""
    if yj.sum() == 0:
        return float(min(max(np.quantile(pj, 0.99), lo), hi)), 0.0
    cands = np.unique(np.clip(np.concatenate([np.quantile(pj, np.linspace(0.3, 0.995, 140)), [0.5]]), lo, hi))
    best_t, best_f = 0.5, -1.0
    for t in cands:
        f = f1_score(yj, pj >= t, zero_division=0)
        if f > best_f + 1e-9:
            best_t, best_f = float(t), float(f)
    return best_t, best_f


def doubtful_threshold(yj: np.ndarray, pj: np.ndarray, present: float, min_recall: float = 0.7) -> float:
    """Mayor umbral <= presente con sensibilidad >= min_recall, con piso de 0.6 x presente."""
    floor = 0.6 * present
    if yj.sum() == 0:
        return round(max(floor, 0.01), 4)
    for t in np.sort(np.unique(pj[pj <= present]))[::-1]:
        if recall_score(yj, pj >= t, zero_division=0) >= min_recall:
            return round(float(max(t, floor)), 4)
    return round(float(floor), 4)


def calibrate_thresholds(y: np.ndarray, p: np.ndarray, keys: list[str]) -> dict:
    out = {}
    for j, k in enumerate(keys):
        t, f = best_f1_threshold(y[:, j], p[:, j])
        out[k] = {"present": round(t, 4), "doubtful": min(doubtful_threshold(y[:, j], p[:, j], t), round(t, 4)),
                  "val_f1": round(f, 4), "val_pos": int(y[:, j].sum())}
    return out


def binarize(p: np.ndarray, keys: list[str], thresholds: dict) -> np.ndarray:
    t = np.array([thresholds[k]["present"] for k in keys])
    return (p >= t).astype(int)


def classification_report(y: np.ndarray, p: np.ndarray, keys: list[str], thresholds: dict) -> dict:
    yhat = binarize(p, keys, thresholds)
    aucs = auc_per_class(y, p)
    per = {}
    for j, k in enumerate(keys):
        per[k] = {"auc": None if aucs[j] is None else round(aucs[j], 4),
                  "f1": round(float(f1_score(y[:, j], yhat[:, j], zero_division=0)), 4),
                  "precision": round(float(precision_score(y[:, j], yhat[:, j], zero_division=0)), 4),
                  "recall": round(float(recall_score(y[:, j], yhat[:, j], zero_division=0)), 4),
                  "positives": int(y[:, j].sum()), "threshold": thresholds[k]["present"]}
    valid = [k for k in keys if per[k]["auc"] is not None]
    return {"per_finding": per,
            "auc_macro": round(float(np.mean([per[k]["auc"] for k in valid])), 4) if valid else None,
            "f1_macro": round(float(np.mean([per[k]["f1"] for k in valid])), 4) if valid else None,
            "precision_macro": round(float(np.mean([per[k]["precision"] for k in valid])), 4) if valid else None,
            "recall_macro": round(float(np.mean([per[k]["recall"] for k in valid])), 4) if valid else None}


def bootstrap_ci(y: np.ndarray, p: np.ndarray, keys: list[str], thresholds: dict, n: int = 1000,
                 seed: int = 42) -> dict:
    """IC 95 % (percentil) de AUC macro y F1 macro remuestreando estudios con reemplazo."""
    rng = np.random.default_rng(seed)
    yhat = binarize(p, keys, thresholds)
    aucs, f1s = [], []
    N = len(y)
    for _ in range(n):
        idx = rng.integers(0, N, N)
        yb, pb, hb = y[idx], p[idx], yhat[idx]
        a, f = [], []
        for j in range(y.shape[1]):
            if 0 < yb[:, j].sum() < N:
                a.append(roc_auc_score(yb[:, j], pb[:, j]))
                f.append(f1_score(yb[:, j], hb[:, j], zero_division=0))
        if a:
            aucs.append(np.mean(a))
            f1s.append(np.mean(f))

    def ci(v):
        return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
    return {"n_boot": n, "auc_macro_ci95": ci(aucs), "f1_macro_ci95": ci(f1s)}
