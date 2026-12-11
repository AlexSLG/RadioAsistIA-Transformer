"""Mapas de calor por hallazgo (trazabilidad visual) y caja delimitadora derivada.

- gradcam: Grad-CAM sobre el último bloque del ViT respecto al margen imagen-texto del hallazgo.
- patch_sim: similitud entre los tokens de parche proyectados y la dirección de texto (pos - neg).
"""
from __future__ import annotations

import logging
import os

import cv2
import numpy as np
import torch
from matplotlib import colormaps
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from .vision import BiomedCLIP, MarginModel, PadInfo

log = logging.getLogger("radioasist.heatmaps")
_CMAP = colormaps["turbo"]


def _normalize(m: np.ndarray) -> np.ndarray:
    m = m.astype(np.float32)
    lo, hi = float(m.min()), float(m.max())
    return (m - lo) / (hi - lo) if hi - lo > 1e-8 else np.zeros_like(m)


def gradcam_maps(clip: BiomedCLIP, x: torch.Tensor, pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """Devuelve [F, 224, 224] en 0..1 (un mapa por fila de pos/neg)."""
    model = MarginModel(clip, pos, neg)
    target_layers = [clip.trunk.blocks[-1].norm1]
    n = pos.shape[0]
    batch = x.repeat(n, 1, 1, 1)
    with torch.enable_grad():
        with GradCAM(model=model, target_layers=target_layers, reshape_transform=clip.reshape_transform) as cam:
            maps = cam(input_tensor=batch, targets=[ClassifierOutputTarget(i) for i in range(n)])
    return np.asarray(maps, dtype=np.float32)


@torch.no_grad()
def patch_sim_maps(clip: BiomedCLIP, x: torch.Tensor, pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    patches = clip.patch_embeddings(x)[0]  # [N, 512]
    direction = torch.tensor(pos - neg, dtype=torch.float32, device=patches.device)  # [F, 512]
    sims = (patches @ direction.T).T.cpu().numpy()  # [F, N]
    gh, gw = clip.grid
    size = x.shape[-1]
    out = []
    for s in sims:
        m = s.reshape(gh, gw)
        m = cv2.resize(m, (size, size), interpolation=cv2.INTER_CUBIC)
        out.append(_normalize(np.clip(m, 0, None) if m.max() > 0 else m))
    return np.stack(out)


def to_original_frame(m224: np.ndarray, pad: PadInfo, max_side: int = 512) -> np.ndarray:
    """Lleva el mapa del cuadrado preprocesado al marco de la imagen original (sin el relleno)."""
    sq = cv2.resize(m224, (pad.size, pad.size), interpolation=cv2.INTER_LINEAR)
    crop = sq[pad.top:pad.top + pad.orig_h, pad.left:pad.left + pad.orig_w]
    scale = min(1.0, max_side / max(pad.orig_w, pad.orig_h))
    w, h = max(1, int(round(pad.orig_w * scale))), max(1, int(round(pad.orig_h * scale)))
    return _normalize(cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR))


def smooth(m: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return m
    k = int(sigma * 4) | 1
    return _normalize(cv2.GaussianBlur(m, (k, k), sigma))


def thorax_mask(gray: np.ndarray) -> tuple[np.ndarray, bool]:
    """Región torácica aproximada SIN entrenamiento (procesamiento clásico de imagen).

    Campos pulmonares = regiones oscuras (Otsu tras CLAHE) que no tocan el borde; se toma la envolvente
    convexa de los dos mayores y se dilata para incluir corazón, mediastino y senos costofrénicos.
    Si la segmentación falla, se usa una elipse central. Devuelve (máscara suave 0-1, segmentación_ok).
    """
    h, w = gray.shape
    g = cv2.createCLAHE(2.0, (8, 8)).apply(cv2.resize(gray, (256, 256)))
    _, th = cv2.threshold(cv2.GaussianBlur(g, (5, 5), 0), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, lab, st, _ = cv2.connectedComponentsWithStats(th)
    comps = [i for i in range(1, n) if st[i, 0] > 2 and st[i, 1] > 2 and st[i, 0] + st[i, 2] < 254
             and st[i, 1] + st[i, 3] < 254 and st[i, 4] > 400]
    comps = sorted(comps, key=lambda i: -st[i, 4])[:2]
    m = np.zeros_like(g)
    for i in comps:
        m[lab == i] = 255
    ok = m.sum() / 255 >= 0.08 * 256 * 256
    if ok:
        hull = cv2.convexHull(cv2.findNonZero(m))
        m = np.zeros_like(g)
        cv2.fillConvexPoly(m, hull, 255)
        m = cv2.dilate(m, np.ones((15, 15), np.uint8))
    else:
        m = np.zeros_like(g)
        cv2.ellipse(m, (128, 135), (105, 110), 0, 0, 360, 255, -1)
    m = cv2.GaussianBlur(m.astype(np.float32) / 255, (31, 31), 10)
    return cv2.resize(m, (w, h)), ok


def bbox_from_map(m: np.ndarray, threshold: float) -> list[float] | None:
    """Caja [x0, y0, x1, y1] normalizada (0-1) de la mayor región sobre el umbral."""
    mask = (m >= threshold * float(m.max())).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None
    # La componente con mayor "masa" de calor (no solo área).
    best, best_mass = None, -1.0
    for i in range(1, n):
        mass = float(m[labels == i].sum())
        if mass > best_mass:
            best, best_mass = i, mass
    x, y, w, h, _ = stats[best]
    H, W = m.shape
    return [round(x / W, 4), round(y / H, 4), round((x + w) / W, 4), round((y + h) / H, 4)]


def save_heatmap_png(m: np.ndarray, path: str) -> None:
    """PNG RGBA superponible: color turbo y transparencia proporcional a la intensidad."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rgba = (_CMAP(m) * 255).astype(np.uint8)
    alpha = np.clip(np.power(m, 1.3) * 235, 0, 235)
    alpha[m < 0.15] = 0
    rgba[..., 3] = alpha.astype(np.uint8)
    Image.fromarray(rgba, mode="RGBA").save(path, optimize=True)


def finding_maps(clip: BiomedCLIP, x: torch.Tensor, pad: PadInfo, pos: np.ndarray, neg: np.ndarray, method: str,
                 blur_sigma: float, gray: np.ndarray | None = None, use_mask: bool = True) -> list[np.ndarray]:
    """Mapas normalizados [0,1] en el marco de la imagen original (uno por par de prompts pos/neg)."""
    if len(pos) == 0:
        return []
    if method == "patch_sim":
        maps = patch_sim_maps(clip, x, pos, neg)
    else:
        try:
            maps = gradcam_maps(clip, x, pos, neg)
        except Exception as e:  # noqa: BLE001
            log.exception("Grad-CAM falló (%s); se usa similitud de parches.", e)
            maps = patch_sim_maps(clip, x, pos, neg)
    out, mask = [], None
    for m in maps:
        mo = smooth(to_original_frame(m, pad), blur_sigma)
        if use_mask and gray is not None:
            if mask is None:
                mask, _ = thorax_mask(cv2.resize(gray, (mo.shape[1], mo.shape[0])))
            mo = _normalize(mo * mask)
        out.append(mo)
    return out


def compute_heatmaps(clip: BiomedCLIP, x: torch.Tensor, pad: PadInfo, keys: list[str],
                     pos: np.ndarray, neg: np.ndarray, method: str, out_dir: str, rel_dir: str,
                     bbox_threshold: float, blur_sigma: float, gray: np.ndarray | None = None,
                     use_mask: bool = True) -> tuple[dict, dict]:
    if not keys:
        return {}, {}
    maps = finding_maps(clip, x, pad, pos, neg, method, blur_sigma, gray=gray, use_mask=use_mask)
    heatmaps, boxes = {}, {}
    for key, mo in zip(keys, maps):
        fname = f"{key}.png"
        save_heatmap_png(mo, os.path.join(out_dir, fname))
        heatmaps[key] = f"{rel_dir}/{fname}"
        boxes[key] = bbox_from_map(mo, bbox_threshold)
    return heatmaps, boxes
