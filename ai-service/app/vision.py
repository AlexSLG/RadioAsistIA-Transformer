"""Envoltorio de BiomedCLIP (ViT-B/16 + PubMedBERT) cargado con open_clip desde Hugging Face.

Provee:
- embeddings de imagen y de texto normalizados (512-d),
- tokens de parche proyectados al espacio conjunto (para mapas por similitud),
- un módulo diferenciable de "margen" imagen-texto por hallazgo (para Grad-CAM).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import open_clip
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

log = logging.getLogger("radioasist.vision")


@dataclass
class PadInfo:
    """Cómo se llevó la imagen original a un cuadrado (para deshacerlo en los mapas)."""
    orig_w: int
    orig_h: int
    size: int
    left: int
    top: int


def load_xray(pil: Image.Image) -> Image.Image:
    """Convierte cualquier entrada a RGB de 8 bits (las radiografías suelen venir en L / I;16)."""
    pil = ImageOps.exif_transpose(pil)
    if pil.mode in ("I;16", "I;16B", "I;16L", "I"):
        arr = np.array(pil).astype(np.float32)
        lo, hi = np.percentile(arr, 0.5), np.percentile(arr, 99.5)
        arr = np.clip((arr - lo) / max(hi - lo, 1e-6), 0, 1) * 255
        pil = Image.fromarray(arr.astype(np.uint8))
    return pil.convert("RGB")


def pad_to_square(pil: Image.Image) -> tuple[Image.Image, PadInfo]:
    w, h = pil.size
    size = max(w, h)
    left, top = (size - w) // 2, (size - h) // 2
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    canvas.paste(pil, (left, top))
    return canvas, PadInfo(w, h, size, left, top)


class BiomedCLIP:
    def __init__(self, model_id: str, device: str = "cpu"):
        hub_id = f"hf-hub:{model_id}"
        log.info("Cargando BiomedCLIP desde %s ...", hub_id)
        self.model, self.preprocess = open_clip.create_model_from_pretrained(hub_id)
        self.tokenizer = open_clip.get_tokenizer(hub_id)
        self.device = device
        self.model.eval().to(device)
        self.model_id = model_id
        visual = self.model.visual
        self.trunk = visual.trunk          # timm VisionTransformer
        self.head = visual.head            # proyección lineal 768 -> 512
        self.grid = self.trunk.patch_embed.grid_size  # (14, 14)
        self.n_prefix = getattr(self.trunk, "num_prefix_tokens", 1)
        self.logit_scale = float(self.model.logit_scale.exp().item())
        log.info("BiomedCLIP listo (grid %s, logit_scale %.1f, device %s)", self.grid, self.logit_scale, device)

    # ---------------- imagen ----------------
    def to_tensor(self, pil_square: Image.Image) -> torch.Tensor:
        return self.preprocess(pil_square).unsqueeze(0).to(self.device)

    def prepare(self, pil: Image.Image) -> tuple[torch.Tensor, PadInfo]:
        sq, pad = pad_to_square(load_xray(pil))
        return self.to_tensor(sq), pad

    @torch.no_grad()
    def encode_image_tensor(self, x: torch.Tensor) -> np.ndarray:
        f = self.model.encode_image(x)
        return F.normalize(f, dim=-1).float().cpu().numpy()

    @torch.no_grad()
    def encode_images(self, pils: list[Image.Image]) -> np.ndarray:
        batch = torch.cat([self.prepare(p)[0] for p in pils], dim=0)
        return self.encode_image_tensor(batch)

    @torch.no_grad()
    def patch_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """Tokens de parche proyectados y normalizados: [B, gh*gw, 512]."""
        tokens = self.trunk.forward_features(x)  # [B, prefix+N, 768] (ya normalizados)
        patches = tokens[:, self.n_prefix:, :]
        return F.normalize(self.head(patches), dim=-1)

    # ---------------- texto ----------------
    @torch.no_grad()
    def encode_texts(self, texts: list[str]) -> np.ndarray:
        tok = self.tokenizer(texts, context_length=256).to(self.device)
        f = self.model.encode_text(tok)
        return F.normalize(f, dim=-1).float().cpu().numpy()

    def prompt_embedding(self, prompts: list[str]) -> np.ndarray:
        """Prompt ensembling: promedio de embeddings normalizados, re-normalizado."""
        e = self.encode_texts(prompts).mean(axis=0)
        return e / (np.linalg.norm(e) + 1e-8)

    def reshape_transform(self, tensor: torch.Tensor) -> torch.Tensor:
        """Para Grad-CAM sobre ViT: tokens [B, 1+N, C] -> mapa [B, C, gh, gw]."""
        gh, gw = self.grid
        t = tensor[:, self.n_prefix:, :]
        t = t.reshape(t.size(0), gh, gw, t.size(2))
        return t.permute(0, 3, 1, 2)


class MarginModel(torch.nn.Module):
    """Salida diferenciable por hallazgo: escala * (sim(img, texto_pos) - sim(img, texto_neg))."""

    def __init__(self, clip: BiomedCLIP, pos: np.ndarray, neg: np.ndarray):
        super().__init__()
        self.model = clip.model  # submódulo registrado (Grad-CAM necesita sus parámetros)
        self.scale = clip.logit_scale
        dev = clip.device
        self.register_buffer("pos", torch.tensor(pos, dtype=torch.float32, device=dev))
        self.register_buffer("neg", torch.tensor(neg, dtype=torch.float32, device=dev))

    def forward(self, x):
        f = F.normalize(self.model.encode_image(x), dim=-1)
        return self.scale * (f @ self.pos.T - f @ self.neg.T)
