"""Servicios transversales: almacenamiento de imágenes, auditoría y cliente del ai-service."""
from __future__ import annotations

import io
import logging
import os
import uuid

import httpx
import numpy as np
from fastapi import HTTPException, Request
from PIL import Image, UnidentifiedImageError
from sqlalchemy.orm import Session

from .config import get_settings
from .models import AuditLog, Notification, User

log = logging.getLogger("radioasist.backend")


# ---------------- almacenamiento ----------------
class StorageService:
    """Abstracción del almacenamiento de imágenes. Hoy: volumen local (/data/images). Futuro: MinIO/S3."""

    def __init__(self, root: str):
        self.root = os.path.abspath(root)

    def _abs(self, rel: str) -> str:
        p = os.path.abspath(os.path.join(self.root, rel))
        if not p.startswith(self.root + os.sep):
            raise HTTPException(400, "Ruta inválida")
        return p

    def save(self, rel: str, data: bytes) -> str:
        p = self._abs(rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(data)
        return rel

    def read(self, rel: str) -> bytes:
        with open(self._abs(rel), "rb") as f:
            return f.read()

    def exists(self, rel: str) -> bool:
        try:
            return os.path.isfile(self._abs(rel))
        except HTTPException:
            return False

    def path(self, rel: str) -> str:
        return self._abs(rel)


_storage: StorageService | None = None


def get_storage() -> StorageService:
    global _storage
    if _storage is None:
        _storage = StorageService(get_settings().images_dir)
    return _storage


ALLOWED_FORMATS = {"PNG", "JPEG"}


def sanitize_image(data: bytes, content_type: str | None) -> tuple[bytes, int, int]:
    """Valida tamaño/tipo (PNG/JPG) y re-codifica a PNG sin metadatos (EXIF, texto, ICC)."""
    s = get_settings()
    if len(data) > s.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"La imagen supera el máximo de {s.max_upload_mb} MB")
    if content_type and content_type not in ("image/png", "image/jpeg", "image/jpg"):
        raise HTTPException(415, "Formato no permitido: solo PNG o JPG (DICOM se agregará más adelante)")
    try:
        im = Image.open(io.BytesIO(data))
        fmt = im.format
        im.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(415, "El archivo no es una imagen PNG/JPG válida") from None
    if fmt not in ALLOWED_FORMATS:
        raise HTTPException(415, "Formato no permitido: solo PNG o JPG")
    if im.width < 128 or im.height < 128:
        raise HTTPException(422, "La imagen es demasiado pequeña (mínimo 128 px)")
    if im.mode in ("I;16", "I;16B", "I;16L", "I"):
        arr = np.array(im).astype(np.float32)
        lo, hi = np.percentile(arr, 0.5), np.percentile(arr, 99.5)
        im = Image.fromarray((np.clip((arr - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8))
    elif im.mode not in ("L", "RGB"):
        im = im.convert("RGB")
    if im.mode == "RGB":
        a = np.asarray(im)
        if np.abs(a[..., 0].astype(int) - a[..., 1]).max() < 3 and np.abs(a[..., 1].astype(int) - a[..., 2]).max() < 3:
            im = im.convert("L")
    # Copia solo los píxeles: elimina EXIF, comentarios, perfiles y cualquier metadato.
    clean = Image.frombytes(im.mode, im.size, im.tobytes())
    max_side = 2048
    if max(clean.size) > max_side:
        clean.thumbnail((max_side, max_side), Image.LANCZOS)
    out = io.BytesIO()
    clean.save(out, format="PNG", optimize=True)
    return out.getvalue(), clean.width, clean.height


def new_study_path() -> str:
    return f"studies/{uuid.uuid4().hex}.png"


# ---------------- auditoría ----------------
def audit(db: Session, user: User | None, accion: str, entidad: str | None = None, entidad_id=None,
          detalle: dict | None = None, request: Request | None = None, commit: bool = True) -> None:
    ip = None
    if request is not None:
        ip = request.headers.get("x-forwarded-for", request.client.host if request.client else None)
    db.add(AuditLog(user_id=user.id if user else None, user_email=user.email if user else None,
                    rol=user.rol if user else None, accion=accion, entidad=entidad,
                    entidad_id=str(entidad_id) if entidad_id is not None else None, detalle=detalle, ip=ip))
    if commit:
        db.commit()


# ---------------- cliente del ai-service ----------------
class AIClient:
    def __init__(self, base_url: str):
        self.base = base_url.rstrip("/")

    def _req(self, method: str, path: str, timeout: float = 30, **kw):
        try:
            with httpx.Client(timeout=timeout) as c:
                r = c.request(method, f"{self.base}{path}", **kw)
        except httpx.HTTPError as e:
            raise HTTPException(503, f"El servicio de IA no está disponible: {e}") from e
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except Exception:  # noqa: BLE001
                detail = r.text
            raise HTTPException(r.status_code if r.status_code in (404, 413, 422, 503) else 502,
                                f"Servicio de IA: {detail}")
        return r.json()

    def health(self) -> dict:
        try:
            return self._req("GET", "/health", timeout=8)
        except HTTPException as e:
            return {"status": "no_disponible", "error": e.detail}

    def model_info(self) -> dict:
        return self._req("GET", "/model/info", timeout=10)

    def start_job(self, image: bytes, lang: str = "es") -> dict:
        return self._req("POST", "/analyze/jobs", timeout=30, files={"image": ("study.png", image, "image/png")},
                         data={"lang": lang})

    def triage(self, image: bytes, timeout: float = 25) -> dict:
        return self._req("POST", "/triage", timeout=timeout, files={"image": ("estudio.png", image, "image/png")})

    def job(self, job_id: str) -> dict:
        return self._req("GET", f"/analyze/jobs/{job_id}", timeout=15)

    def analyze_sync(self, image: bytes) -> dict:
        return self._req("POST", "/analyze", timeout=300, files={"image": ("study.png", image, "image/png")})

    def get_config(self) -> dict:
        return self._req("GET", "/config")

    def put_config(self, config: dict, user: str, comment: str | None) -> dict:
        return self._req("PUT", "/config", json={"config": config, "user": user, "comment": comment}, timeout=120)

    def chat(self, payload: dict) -> dict:
        return self._req("POST", "/chat", json=payload, timeout=90)

    def set_mode(self, mode: str, user: str) -> dict:
        return self._req("PUT", "/config/mode", json={"mode": mode, "user": user}, timeout=60)

    def reindex(self) -> dict:
        return self._req("POST", "/reindex/knowledge", timeout=600)

    def add_knowledge(self, title: str, text: str, finding_key: str | None, source: str | None) -> dict:
        return self._req("POST", "/knowledge", json={"title": title, "text": text, "finding_key": finding_key,
                                                     "source": source}, timeout=120)

    def list_knowledge(self) -> dict:
        return self._req("GET", "/knowledge")

    def add_case(self, payload: dict) -> dict:
        return self._req("POST", "/cases", json=payload, timeout=120)

    def explain(self, report_text: str, finding_ids: list[str]) -> dict:
        return self._req("POST", "/explain", json={"report_text": report_text, "finding_ids": finding_ids}, timeout=120)


def get_ai() -> AIClient:
    return AIClient(get_settings().ai_service_url)


def apply_triage(study, findings: list[dict], source: str, mode: str | None = None) -> None:
    """Marca el estudio como URGENTE si algún hallazgo urgente (configurable) queda "presente"."""
    urg = [f.get("name") or f.get("finding_id") for f in findings if f.get("urgent") and f.get("status") == "presente"]
    study.urgente = bool(urg)
    study.hallazgos_urgentes = urg
    study.triaje = {"origen": source, "modo": mode,
                    "hallazgos": [{"finding_id": f.get("finding_id"), "name": f.get("name"), "status": f.get("status"),
                                   "probability": f.get("probability")} for f in findings
                                  if f.get("status") in ("presente", "dudoso")]}


def triage_study(study, image: bytes) -> bool:
    """Triaje al subir (mejor esfuerzo: si el ai-service no responde, el estudio queda sin marcar)."""
    try:
        res = get_ai().triage(image)
    except Exception as e:  # noqa: BLE001
        log.warning("Triaje no disponible para el estudio %s: %s", getattr(study, "id", "?"), e)
        return False
    apply_triage(study, res.get("findings", []), "triaje", res.get("inference_mode"))
    return True


def notify(db: Session, user_ids, tipo: str, titulo: str, mensaje: str | None = None, enlace: str | None = None) -> int:
    """Crea una notificación interna para cada usuario (se confirma junto con la transacción en curso)."""
    n = 0
    for uid in {u for u in user_ids if u}:
        db.add(Notification(user_id=uid, tipo=tipo, titulo=titulo[:160], mensaje=mensaje, enlace=enlace))
        n += 1
    return n
