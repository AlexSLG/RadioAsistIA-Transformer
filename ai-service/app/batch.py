"""Cálculo por lotes de las tres fuentes (zero-shot, votos RAG, linear probe) sobre embeddings en caché.

Reproduce exactamente lo que hace Analyzer.score() en línea, pero vectorizado, para validación y evaluación.
Los votos RAG se calculan contra el índice = conjunto de ENTRENAMIENTO (nunca contra validación/prueba).
"""
from __future__ import annotations

import os

import numpy as np

from app.findings import logit

MODES = ("zero_shot", "zero_shot_rag", "probe", "ensemble")
MODE_LABELS = {"zero_shot": "Zero-shot", "zero_shot_rag": "Zero-shot + RAG", "probe": "Linear probe",
               "ensemble": "Ensamble"}


def load_npz(ai_data_dir: str, name: str):
    d = np.load(os.path.join(ai_data_dir, "embeddings", f"{name}.npz"), allow_pickle=False)
    return d["emb"].astype(np.float32), d["y"].astype(int), [str(k) for k in d["keys"]], [str(u) for u in d["uids"]]


def zero_shot_batch(an, cfg: dict, X: np.ndarray) -> np.ndarray:
    keys, pos, neg = an.prompt_embeddings(cfg)
    M = X @ pos.T - X @ neg.T
    stats = an.zs_stats() or {}
    zs = cfg.get("zero_shot", {})
    out = np.zeros_like(M)
    for j, k in enumerate(keys):
        st = stats.get(k)
        if zs.get("calibration") == "standardized" and st and st.get("std", 0) > 1e-6:
            z = (M[:, j] - st["mean"]) / st["std"]
            out[:, j] = 1 / (1 + np.exp(-np.clip(zs.get("slope", 1.5) * z + logit(st.get("prevalence", 0.1)), -50, 50)))
        else:
            out[:, j] = 1 / (1 + np.exp(-np.clip(an.clip.logit_scale * M[:, j] / max(zs.get("temperature", 1.0), 1e-3), -50, 50)))
    return out


def rag_votes_batch(X: np.ndarray, index_emb: np.ndarray, index_y: np.ndarray, k: int,
                    exclude_self: bool = False) -> np.ndarray:
    sims = X @ index_emb.T
    if exclude_self:
        np.fill_diagonal(sims, -np.inf)
    nn = np.argpartition(-sims, kth=min(k, sims.shape[1] - 1), axis=1)[:, :k]
    w = np.maximum(np.take_along_axis(sims, nn, axis=1), 1e-6)
    return (w[:, :, None] * index_y[nn]).sum(1) / w.sum(1, keepdims=True)


def all_sources(an, cfg: dict, X: np.ndarray, index_emb: np.ndarray, index_y: np.ndarray, probe=None) -> dict:
    k = int(cfg["rag"].get("k_votes", 15))
    out = {"zero_shot": zero_shot_batch(an, cfg, X), "rag": rag_votes_batch(X, index_emb, index_y, k)}
    if probe is not None:
        out["probe"] = probe.predict_batch(X)
    return out


def combine(src: dict, w: dict) -> np.ndarray:
    parts = [(float(w.get("w_zero_shot", 0)), src["zero_shot"]), (float(w.get("w_rag", 0)), src.get("rag")),
             (float(w.get("w_probe", 0)), src.get("probe"))]
    parts = [(a, p) for a, p in parts if a > 0 and p is not None]
    tot = sum(a for a, _ in parts) or 1.0
    return sum(a * p for a, p in parts) / tot
