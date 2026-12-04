"""Embeddings de texto multilingües con intfloat/multilingual-e5-small (384-d, mean pooling)."""
from __future__ import annotations

import logging

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoTokenizer

log = logging.getLogger("radioasist.text_embed")


class TextEmbedder:
    dim = 384

    def __init__(self, model_id: str, device: str = "cpu"):
        log.info("Cargando %s ...", model_id)
        # Solo los archivos necesarios (evita descargar las variantes ONNX del repositorio).
        path = snapshot_download(
            model_id,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "sentencepiece.bpe.model", "*.model"],
        )
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModel.from_pretrained(path).eval().to(device)
        self.device = device
        self.model_id = model_id

    @torch.no_grad()
    def _encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch_size):
            batch = self.tokenizer(texts[i:i + batch_size], padding=True, truncation=True,
                                   max_length=512, return_tensors="pt").to(self.device)
            h = self.model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).float()
            emb = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            out.append(F.normalize(emb, dim=-1).cpu().numpy())
        return np.concatenate(out, axis=0) if out else np.zeros((0, self.dim), dtype=np.float32)

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode([f"query: {t}" for t in texts])

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode([f"passage: {t}" for t in texts])
