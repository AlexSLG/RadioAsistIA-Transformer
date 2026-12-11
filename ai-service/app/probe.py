"""Linear probe sobre BiomedCLIP congelado: cabeza multietiqueta de 8 hallazgos sobre el embedding de 512-d.

Dos arquitecturas (ver config/probe.yaml):
  - linear: regresión logística multietiqueta (512 -> 8)
  - mlp:    512 -> 256 -> 8 con ReLU + Dropout

El checkpoint (models/probe_v1.pt) guarda pesos, arquitectura, claves, estandarización (media/desv. del
conjunto de ENTRENAMIENTO), umbrales calibrados en VALIDACIÓN e hiperparámetros.
"""
from __future__ import annotations

import logging
import os

import numpy as np
import torch
from torch import nn

log = logging.getLogger("radioasist.probe")


class ProbeHead(nn.Module):
    def __init__(self, arch: str, n_out: int, dim: int = 512, hidden: int = 256, dropout: float = 0.3):
        super().__init__()
        self.arch = arch
        if arch == "linear":
            self.net = nn.Linear(dim, n_out)
        elif arch == "mlp":
            self.net = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, n_out))
        else:
            raise ValueError(f"Arquitectura desconocida: {arch}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # logits
        return self.net(x)


class Probe:
    """Cabeza entrenada lista para inferencia (CPU, una imagen o un lote)."""

    def __init__(self, ckpt: dict):
        self.ckpt = ckpt
        self.keys: list[str] = list(ckpt["keys"])
        self.arch: str = ckpt["arch"]
        self.version: str = ckpt.get("version", "probe_v1")
        hp = ckpt.get("hparams", {})
        self.model = ProbeHead(self.arch, len(self.keys), hidden=int(hp.get("hidden", 256)),
                               dropout=float(hp.get("dropout", 0.0)))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.mean = np.asarray(ckpt["mean"], np.float32)
        self.std = np.asarray(ckpt["std"], np.float32)
        self.thresholds: dict = ckpt.get("thresholds", {})

    @torch.no_grad()
    def predict_batch(self, embs: np.ndarray) -> np.ndarray:
        x = (np.asarray(embs, np.float32) - self.mean) / self.std
        return torch.sigmoid(self.model(torch.from_numpy(x))).numpy()

    def predict(self, emb: np.ndarray) -> dict[str, float]:
        return dict(zip(self.keys, self.predict_batch(emb[None, :])[0].tolist()))

    def info(self) -> dict:
        return {"version": self.version, "arch": self.arch, "created": self.ckpt.get("created"),
                "val_auc_macro": self.ckpt.get("val_metrics", {}).get("auc_macro"),
                "hparams": self.ckpt.get("hparams", {})}


def load_probe(path: str) -> Probe | None:
    if not path or not os.path.exists(path):
        log.info("Sin linear probe en %s: el modo 'linear probe' y el ensamble no estarán disponibles.", path)
        return None
    try:
        p = Probe(torch.load(path, map_location="cpu", weights_only=False))
        log.info("Linear probe cargado: %s (%s)", p.version, p.arch)
        return p
    except Exception as e:  # noqa: BLE001
        log.warning("No se pudo cargar el linear probe %s: %s", path, e)
        return None
