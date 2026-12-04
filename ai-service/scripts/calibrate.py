"""Calibración de umbrales por hallazgo SIN entrenar modelos (make calibrate).

Usa solo el índice RAG (nunca el conjunto de prueba): para una muestra de casos indexados calcula el puntaje
combinado con kNN *leave-one-out* (el caso se excluye de sus propios vecinos) y elige, por hallazgo:
  - umbral "presente": el que maximiza F1 en esa validación interna,
  - umbral "dudoso": el mayor umbral (<= presente) con sensibilidad >= 0.70, con piso de 0.6 x umbral presente.
También compara pesos de fusión y guarda una nueva versión de model_config (versionada y reversible).

  python scripts/calibrate.py [--n-val 800] [--dry-run]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.analyzer import Analyzer  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.findings import knn_votes, score_findings, zero_shot_probs  # noqa: E402


def fused_scores(an: Analyzer, cfg: dict, embs: np.ndarray, labels: list[list[str]], idx: np.ndarray,
                 w_rag: float | None = None) -> tuple[np.ndarray, list[str]]:
    keys, pos, neg = an.prompt_embeddings(cfg)
    stats = an.zs_stats()
    k_votes = int(cfg["rag"].get("k_votes", 15))
    sims = embs[idx] @ embs.T
    sims[np.arange(len(idx)), idx] = -np.inf  # leave-one-out
    nn = np.argsort(-sims, axis=1)[:, :k_votes]
    c = json.loads(json.dumps(cfg))
    if w_rag is not None:
        c["fusion"] = {"w_zero_shot": 1 - w_rag, "w_rag": w_rag}
    out = np.zeros((len(idx), len(keys)))
    for row, i in enumerate(idx):
        e = embs[i]
        margins = dict(zip(keys, (e @ pos.T - e @ neg.T).tolist()))
        zs = zero_shot_probs(margins, c, stats, an.clip.logit_scale)
        neigh = [{"similarity": float(sims[row, j]), "labels": labels[j]} for j in nn[row]]
        res = score_findings(c, zs, knn_votes(neigh, keys), use_rag=True)
        out[row] = [r["probability"] for r in res]
    return out, keys


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-val", type=int, default=800)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    s = get_settings()
    rng = np.random.default_rng(s.seed)

    an = Analyzer(s)
    an.load()
    cfg = an.config(max_age_s=0)
    embs, labels = an.store.all_case_embeddings()
    if len(embs) < 100:
        sys.exit("El índice tiene muy pocos casos: ejecute primero 'make index'.")
    idx = rng.choice(len(embs), size=min(args.n_val, len(embs)), replace=False)
    keys = [f["key"] for f in cfg["findings"]]
    y = np.array([[1 if k in labels[i] else 0 for k in keys] for i in idx])

    # 1) Peso de fusión: AUC macro en validación interna
    weights = {}
    for w in (0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0):
        sc, _ = fused_scores(an, cfg, embs, labels, idx, w_rag=w)
        aucs = [roc_auc_score(y[:, j], sc[:, j]) for j in range(len(keys)) if 0 < y[:, j].sum() < len(y)]
        weights[w] = float(np.mean(aucs))
    best_w = max(weights, key=weights.get)
    print("AUC macro por peso RAG:", {k: round(v, 4) for k, v in weights.items()}, "-> mejor", best_w)

    # 2) Umbrales con el peso elegido
    cfg["fusion"] = {"w_zero_shot": round(1 - best_w, 2), "w_rag": round(best_w, 2)}
    sc, _ = fused_scores(an, cfg, embs, labels, idx)
    grid = np.round(np.arange(0.02, 0.95, 0.01), 2)
    lines = ["# Calibración de umbrales (validación interna sobre el índice, leave-one-out)", "",
             f"Fecha: {dt.datetime.now():%Y-%m-%d %H:%M} · casos de validación: {len(idx)} · semilla {s.seed}",
             f"Peso RAG elegido: **{best_w}** (AUC macro por peso: {', '.join(f'{k}: {v:.3f}' for k, v in weights.items())})", "",
             "| Hallazgo | Positivos | Umbral presente | F1 | Umbral dudoso | Sensibilidad (dudoso) |", "|---|---|---|---|---|---|"]
    for j, f in enumerate(cfg["findings"]):
        yj, pj = y[:, j], sc[:, j]
        if yj.sum() < 15:  # muy pocos positivos: el umbral no sería fiable, se restaura el valor base
            fb = next(b for b in an.base_cfg["findings"] if b["key"] == f["key"])
            f["threshold_present"], f["threshold_doubtful"] = fb["threshold_present"], fb["threshold_doubtful"]
            lines.append(f"| {f['name_es']} | {int(yj.sum())} | {f['threshold_present']} (sin cambio: < 15 positivos) | — | {f['threshold_doubtful']} | — |")
            continue
        f1s = [f1_score(yj, pj >= t, zero_division=0) for t in grid]
        tp = float(grid[int(np.argmax(f1s))])
        rec_ok = [t for t in grid if t <= tp and (pj[yj == 1] >= t).mean() >= 0.70]
        td = max(float(max(rec_ok)) if rec_ok else 0.0, round(tp * 0.6, 2))
        td = min(td, tp)
        if td >= tp:
            td = round(max(0.01, tp * 0.75), 2)
        f["threshold_present"], f["threshold_doubtful"] = round(tp, 2), round(td, 2)
        lines.append(f"| {f['name_es']} | {int(yj.sum())} | {tp:.2f} | {max(f1s):.3f} | {td:.2f} | {(pj[yj == 1] >= td).mean():.2f} |")
    lines += ["", "Estos umbrales se guardan como una nueva versión de `model_config` (el Administrador puede ajustarlos o revertirlos).",
              "No se entrena ni se modifica ningún peso de los modelos: solo se eligen puntos de decisión."]
    text = "\n".join(lines)
    print(text)
    os.makedirs(s.reports_dir, exist_ok=True)
    with open(os.path.join(s.reports_dir, "calibration.md"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    if not args.dry_run:
        res = an.save_config(cfg, "calibrate.py", "Calibración automática de umbrales (validación interna leave-one-out)")
        print("Nueva versión de configuración:", res["version"])


if __name__ == "__main__":
    main()
