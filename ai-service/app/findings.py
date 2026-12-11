"""Configuración de hallazgos y puntaje combinado (zero-shot BiomedCLIP + votos kNN del RAG + linear probe)."""
from __future__ import annotations

import copy
import logging
import math

import numpy as np
import yaml

log = logging.getLogger("radioasist.findings")

EDITABLE_FINDING_FIELDS = {"threshold_present", "threshold_doubtful", "prompts", "negatives", "name_es"}


def load_base_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def merge_config(base: dict, override: dict | None) -> dict:
    """Aplica sobre la configuración base lo editado por el Administrador (umbrales, prompts, pesos)."""
    cfg = copy.deepcopy(base)
    if not override:
        return cfg
    for section in ("fusion", "zero_shot", "rag", "heatmap", "report", "inference", "modes", "urgent"):
        if isinstance(override.get(section), dict):
            cfg.setdefault(section, {}).update(override[section])
    ov_findings = {f["key"]: f for f in override.get("findings", []) if isinstance(f, dict) and "key" in f}
    for f in cfg["findings"]:
        o = ov_findings.get(f["key"])
        if o:
            for k in EDITABLE_FINDING_FIELDS:
                if k in o and o[k] not in (None, "", []):
                    f[k] = o[k]
    cfg["version"] = override.get("version", cfg.get("version", 1))
    return cfg


def validate_config(cfg: dict) -> list[str]:
    errors = []
    for f in cfg.get("findings", []):
        tp, td = f.get("threshold_present"), f.get("threshold_doubtful")
        if not (isinstance(tp, (int, float)) and isinstance(td, (int, float))):
            errors.append(f"{f.get('key')}: umbrales inválidos")
            continue
        if not (0 < td <= tp < 1):
            errors.append(f"{f['key']}: debe cumplirse 0 < umbral_dudoso <= umbral_presente < 1")
        if not f.get("prompts") or not f.get("negatives"):
            errors.append(f"{f['key']}: se requiere al menos un prompt positivo y uno negativo")
    fu = cfg.get("fusion", {})
    ws = [float(fu.get(k, 0) or 0) for k in ("w_zero_shot", "w_rag", "w_probe")]
    if min(ws) < 0 or sum(ws) <= 0:
        errors.append("fusión: los pesos deben ser no negativos y sumar más que 0")
    mode = (cfg.get("inference") or {}).get("mode")
    if mode and mode not in ("zero_shot", "zero_shot_rag", "probe", "ensemble"):
        errors.append(f"modo de inferencia desconocido: {mode}")
    return errors


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(min(x, 50), -50)))


def logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def zero_shot_probs(margins: dict[str, float], cfg: dict, stats: dict | None, logit_scale: float) -> dict[str, float]:
    """margins[key] = cos(img, pos) - cos(img, neg)."""
    zs = cfg.get("zero_shot", {})
    method = zs.get("calibration", "softmax")
    out = {}
    for key, m in margins.items():
        st = (stats or {}).get(key)
        if method == "standardized" and st and st.get("std", 0) > 1e-6:
            z = (m - st["mean"]) / st["std"]
            prior = st.get("prevalence", 0.1)
            out[key] = sigmoid(zs.get("slope", 1.5) * z + logit(prior))
        else:
            out[key] = sigmoid(logit_scale * m / max(zs.get("temperature", 1.0), 1e-3))
    return out


def knn_votes(neighbors: list[dict], keys: list[str]) -> dict[str, float]:
    """Proporción (ponderada por similitud) de vecinos que presentan cada hallazgo."""
    if not neighbors:
        return {k: 0.0 for k in keys}
    w = np.array([max(float(n["similarity"]), 1e-6) for n in neighbors])
    votes = {}
    for k in keys:
        has = np.array([1.0 if k in (n.get("labels") or []) else 0.0 for n in neighbors])
        votes[k] = float((w * has).sum() / w.sum())
    return votes


def status_for(p: float, f: dict) -> str:
    if p >= f["threshold_present"]:
        return "presente"
    if p >= f["threshold_doubtful"]:
        return "dudoso"
    return "ausente"


def score_findings(cfg: dict, zs: dict[str, float], votes: dict[str, float] | None, use_rag: bool = True,
                   probe: dict[str, float] | None = None) -> list[dict]:
    """Promedio ponderado de las fuentes disponibles. Una fuente sin datos (RAG desactivado, probe ausente)
    se excluye y los pesos restantes se renormalizan."""
    fu = cfg.get("fusion", {})
    w_zs, w_rag, w_pr = (float(fu.get("w_zero_shot", 0.5) or 0), float(fu.get("w_rag", 0.5) or 0),
                         float(fu.get("w_probe", 0) or 0))
    if not use_rag or votes is None:
        w_rag = 0.0
    if probe is None:
        w_pr = 0.0
    if w_zs + w_rag + w_pr <= 0:  # p. ej. modo "probe" sin probe cargado: se recurre al zero-shot
        w_zs = 1.0
    total = w_zs + w_rag + w_pr
    urgent_keys = set((cfg.get("urgent") or {}).get("findings", []))
    results = []
    for f in cfg["findings"]:
        k = f["key"]
        p_zs = float(zs.get(k, 0.0))
        p_rag = float(votes.get(k, 0.0)) if (votes is not None and use_rag) else None
        p_pr = float(probe.get(k, 0.0)) if probe is not None else None
        p = (w_zs * p_zs + w_rag * (p_rag or 0.0) + w_pr * (p_pr or 0.0)) / total
        results.append({
            "finding_id": k,
            "name": f["name_es"],
            "probability": round(p, 4),
            "status": status_for(p, f),
            "urgent": k in urgent_keys if urgent_keys else bool(f.get("urgent", False)),
            "sources": {
                "zero_shot": round(p_zs, 4),
                "rag_votes": None if p_rag is None else round(p_rag, 4),
                "probe": None if p_pr is None else round(p_pr, 4),
                "w_zero_shot": round(w_zs / total, 3),
                "w_rag": round(w_rag / total, 3),
                "w_probe": round(w_pr / total, 3),
            },
            "thresholds": {"present": f["threshold_present"], "doubtful": f["threshold_doubtful"]},
        })
    # Coherencia: si hay hallazgos patológicos presentes, "normal" no puede quedar presente.
    patho_present = any(r["status"] == "presente" for r in results if r["finding_id"] != "normal")
    for r in results:
        if r["finding_id"] == "normal" and patho_present and r["status"] == "presente":
            r["status"] = "dudoso"
    return results
