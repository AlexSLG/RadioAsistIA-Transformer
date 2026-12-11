"""Ajusta en VALIDACIÓN los pesos del ensamble y los umbrales por hallazgo de cada modo de inferencia.

Modos: zero_shot · zero_shot_rag · probe · ensemble (zero-shot + votos RAG + linear probe).
  - Pesos por búsqueda en rejilla maximizando el AUC macro de validación.
  - Umbral "presente" por hallazgo = máximo F1 en validación; "dudoso" = sensibilidad >= 0,70.
  - Modo por defecto: el ensamble si su AUC macro de validación es >= al del mejor modo individual.
Guarda ai-service/models/fusion_v1.json y una nueva versión de model_config (versionada y reversible) con los
presets de los cuatro modos, de modo que el Administrador puede cambiar de modo desde el panel.

El conjunto de PRUEBA no se usa.   python scripts/fit_fusion.py [--dry-run] [--step 0.1]
"""
from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.analyzer import Analyzer  # noqa: E402
from app.batch import MODE_LABELS, all_sources, combine, load_npz  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.metrics import auc_macro, calibrate_thresholds, classification_report  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--step", type=float, default=0.1)
    args = ap.parse_args(argv)
    np.random.seed(42)
    an = Analyzer(get_settings())
    an.load()
    if not an.ready:
        sys.exit(f"Modelos no disponibles: {an.load_error}")
    if an.probe is None:
        sys.exit("No hay linear probe (models/probe_v1.pt). Ejecute antes scripts/train_probe.py")
    cfg = an.config(max_age_s=0)
    Xtr, Ytr, keys, _ = load_npz(an.s.ai_data_dir, "train")
    Xva, Yva, keys_v, _ = load_npz(an.s.ai_data_dir, "val")
    assert keys == keys_v == [f["key"] for f in cfg["findings"]]
    an.recompute_zs_stats()  # estadísticas no supervisadas sobre el índice (= entrenamiento)
    src = all_sources(an, cfg, Xva, Xtr, Ytr, an.probe)

    grid = np.round(np.arange(0, 1 + 1e-9, args.step), 3)
    cands = {
        "zero_shot": [{"w_zero_shot": 1.0, "w_rag": 0.0, "w_probe": 0.0}],
        "zero_shot_rag": [{"w_zero_shot": float(round(1 - r, 3)), "w_rag": float(r), "w_probe": 0.0} for r in grid if r < 1],
        "probe": [{"w_zero_shot": 0.0, "w_rag": 0.0, "w_probe": 1.0}],
        "ensemble": [{"w_zero_shot": float(a), "w_rag": float(b), "w_probe": float(round(1 - a - b, 3))}
                     for a, b in itertools.product(grid, grid) if a + b <= 1 + 1e-9 and 1 - a - b > 1e-9],
    }
    modes = {}
    for mode, ws in cands.items():
        scored = [(auc_macro(Yva, combine(src, w)), w) for w in ws]
        best_auc, best_w = max(scored, key=lambda t: t[0])
        p = combine(src, best_w)
        thr = calibrate_thresholds(Yva, p, keys)
        rep = classification_report(Yva, p, keys, thr)
        modes[mode] = {"label": MODE_LABELS[mode], "weights": best_w, "thresholds": thr,
                       "val": {"auc_macro": rep["auc_macro"], "f1_macro": rep["f1_macro"],
                               "per_finding_auc": {k: v["auc"] for k, v in rep["per_finding"].items()}},
                       "grid_size": len(ws)}
        print(f"{mode:14s} pesos={best_w} · val AUC {rep['auc_macro']} · F1 {rep['f1_macro']}")

    singles = max(modes[m]["val"]["auc_macro"] for m in ("zero_shot", "zero_shot_rag", "probe"))
    default = "ensemble" if modes["ensemble"]["val"]["auc_macro"] >= singles else \
        max(("zero_shot", "zero_shot_rag", "probe"), key=lambda m: modes[m]["val"]["auc_macro"])
    out = {"created": dt.datetime.now().isoformat(timespec="seconds"), "probe": an.probe.info(),
           "n_val": int(len(Yva)), "n_index": int(len(Ytr)), "default_mode": default, "modes": modes}
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    with open(os.path.join(ROOT, "models", "fusion_v1.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(f"Modo por defecto: {default}")
    if args.dry_run:
        return
    preset = modes[default]
    new = {
        "inference": {"mode": default, "probe_version": an.probe.version},
        "fusion": dict(preset["weights"]),
        "modes": {m: {"weights": v["weights"], "val_auc_macro": v["val"]["auc_macro"], "val_f1_macro": v["val"]["f1_macro"],
                      "thresholds": {k: {"present": t["present"], "doubtful": t["doubtful"]} for k, t in v["thresholds"].items()}}
                  for m, v in modes.items()},
        "findings": [{"key": k, "threshold_present": preset["thresholds"][k]["present"],
                      "threshold_doubtful": preset["thresholds"][k]["doubtful"]} for k in keys],
    }
    res = an.save_config(new, "fit_fusion", f"Sprint 3: {MODE_LABELS[default]} calibrado en validación "
                                            f"(n={len(Yva)}), probe {an.probe.version}")
    print(f"model_config versión {res['version']} guardada")


if __name__ == "__main__":
    main()
