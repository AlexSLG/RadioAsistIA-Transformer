"""API del ai-service de RadioAsist IA (solo accesible por la red interna del compose)."""
from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .analyzer import STAGES, Analyzer
from .config import get_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("radioasist.api")

settings = get_settings()
analyzer = Analyzer(settings)
executor = ThreadPoolExecutor(max_workers=1)
jobs: dict[str, dict] = {}
MAX_IMAGE_BYTES = 15 * 1024 * 1024


@asynccontextmanager
async def lifespan(_: FastAPI):
    def _load():
        analyzer.load()
        if analyzer.ready:
            analyzer.llm.warmup()
    threading.Thread(target=_load, daemon=True).start()
    yield


app = FastAPI(title="RadioAsist IA — ai-service", version=settings.model_version, lifespan=lifespan)


# ---------------- estado ----------------
@app.get("/health")
def health():
    llm = analyzer.llm.status()
    return {
        "status": "ok" if analyzer.ready else ("error" if analyzer.load_error else "cargando"),
        "models_loaded": analyzer.ready,
        "load_error": analyzer.load_error,
        "model_version": settings.model_version,
        "device": analyzer.device_info,
        "ollama": llm,
        "index": analyzer.store.counts(),
    }


@app.get("/health/ready")
def ready():
    if not analyzer.ready:
        return JSONResponse({"ready": False, "error": analyzer.load_error}, status_code=503)
    return {"ready": True}


@app.get("/model/info")
def model_info():
    cfg = analyzer.config()
    active = None
    try:
        active = analyzer.store.active_config()
    except Exception:  # noqa: BLE001
        pass
    meta = None
    try:
        meta = analyzer.store.get_meta("dataset")
    except Exception:  # noqa: BLE001
        pass
    return {
        "model_version": settings.model_version,
        "vision_model": settings.biomedclip_model,
        "vision_architecture": "ViT-B/16 (BiomedCLIP, open_clip) + PubMedBERT",
        "text_embedding_model": settings.text_embed_model,
        "llm_model": settings.llm_model,
        "device": analyzer.device_info,
        "config_version": cfg.get("version", 1),
        "config_updated_at": active["created_at"].isoformat() if active else None,
        "config_updated_by": active.get("created_by") if active else None,
        "fusion": cfg["fusion"],
        "inference_mode": (cfg.get("inference") or {}).get("mode", "zero_shot_rag"),
        "modes": {m: {"val_auc_macro": v.get("val_auc_macro"), "val_f1_macro": v.get("val_f1_macro"),
                      "weights": v.get("weights")} for m, v in (cfg.get("modes") or {}).items()},
        "probe": analyzer.probe.info() if analyzer.probe else None,
        "urgent_findings": (cfg.get("urgent") or {}).get("findings", []),
        "test_metrics": _test_metrics_summary(),
        "zero_shot": cfg["zero_shot"],
        "rag": cfg["rag"],
        "heatmap": cfg["heatmap"],
        "thresholds": {f["key"]: {"name": f["name_es"], "present": f["threshold_present"],
                                  "doubtful": f["threshold_doubtful"]} for f in cfg["findings"]},
        "index": analyzer.store.counts(),
        "dataset": meta,
        "zero_shot_stats_available": bool(analyzer.zs_stats()) if analyzer.ready else False,
    }


def _test_metrics_summary() -> dict | None:
    """Resumen de reports/metrics.json (make eval) para el panel del Administrador."""
    path = os.path.join(settings.reports_dir, "metrics.json")
    try:
        with open(path, encoding="utf-8") as fh:
            m = json.load(fh)
    except Exception:  # noqa: BLE001
        return None
    models = m.get("classification", {}).get("models", {})
    order = ["zero_shot", "zero_shot_rag", "probe_linear", "probe_mlp", "ensemble"]
    models = dict(sorted(models.items(), key=lambda kv: order.index(kv[0]) if kv[0] in order else 99))
    return {"created": m.get("created"), "n_test": m.get("classification", {}).get("n"),
            "models": {k: {"label": v.get("label"), "auc_macro": v.get("auc_macro"), "f1_macro": v.get("f1_macro"),
                           "auc_macro_ci95": v.get("bootstrap", {}).get("auc_macro_ci95"),
                           "f1_macro_ci95": v.get("bootstrap", {}).get("f1_macro_ci95")}
                       for k, v in models.items()}}


# ---------------- análisis ----------------
async def _read_image(image: UploadFile) -> bytes:
    data = await image.read()
    if not data:
        raise HTTPException(400, "Imagen vacía")
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "Imagen demasiado grande")
    return data


def _check_ready():
    if not analyzer.ready:
        raise HTTPException(503, analyzer.load_error or "El modelo se está cargando, intente en unos segundos")


@app.post("/analyze")
async def analyze(image: UploadFile = File(...), lang: str = Form("es"), use_rag: bool = Form(True),
                  use_llm: bool = Form(True), with_heatmaps: bool = Form(True)):
    _check_ready()
    data = await _read_image(image)
    try:
        return analyzer.analyze(data, lang=lang, use_rag=use_rag, use_llm=use_llm, with_heatmaps=with_heatmaps)
    except Exception as e:  # noqa: BLE001
        log.exception("Error en /analyze")
        raise HTTPException(422, f"No se pudo analizar la imagen: {e}") from e


@app.post("/triage")
async def triage(image: UploadFile = File(...)):
    """Triaje rápido al subir un estudio: hallazgos + bandera de urgencia (sin mapas ni informe)."""
    _check_ready()
    data = await _read_image(image)
    try:
        return analyzer.triage(data)
    except Exception as e:  # noqa: BLE001
        log.exception("Error en /triage")
        raise HTTPException(422, f"No se pudo clasificar la imagen: {e}") from e


def _job_view(j: dict) -> dict:
    return {k: v for k, v in j.items() if k != "result"} | ({"result": j["result"]} if j.get("result") else {})


@app.post("/analyze/jobs")
async def analyze_job(image: UploadFile = File(...), lang: str = Form("es"), use_rag: bool = Form(True),
                      use_llm: bool = Form(True)):
    """Análisis asíncrono con progreso por etapas (para la interfaz)."""
    _check_ready()
    data = await _read_image(image)
    job_id = uuid.uuid4().hex
    job = {"job_id": job_id, "status": "en_cola", "stage": None, "stage_index": -1,
           "stages": [{"key": k, "label": lbl} for k, lbl in STAGES], "created_at": time.time(),
           "result": None, "error": None}
    jobs[job_id] = job

    def progress(i):
        job.update(status="procesando", stage=STAGES[i][0], stage_index=i)

    def run():
        try:
            job["result"] = analyzer.analyze(data, lang=lang, use_rag=use_rag, use_llm=use_llm, progress=progress)
            job.update(status="completado", stage="completado", stage_index=len(STAGES))
        except Exception as e:  # noqa: BLE001
            log.exception("Error en job %s", job_id)
            job.update(status="error", error=str(e))
        finally:
            job["finished_at"] = time.time()

    executor.submit(run)
    # limpieza de trabajos viejos
    for jid in [j for j, v in jobs.items() if time.time() - v["created_at"] > 3600]:
        jobs.pop(jid, None)
    return {"job_id": job_id, "status": job["status"]}


@app.get("/analyze/jobs/{job_id}")
def get_job(job_id: str):
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Trabajo no encontrado")
    return _job_view(job)


# ---------------- mantenimiento del modelo ----------------
@app.get("/config")
def get_config():
    cfg = analyzer.config(max_age_s=0)
    history = []
    try:
        history = analyzer.store.config_history()
    except Exception:  # noqa: BLE001
        pass
    return {"config": cfg, "history": history}


class ConfigUpdate(BaseModel):
    config: dict
    user: str | None = None
    comment: str | None = None


@app.put("/config")
def put_config(body: ConfigUpdate):
    try:
        res = analyzer.save_config(body.config, body.user, body.comment)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    if analyzer.ready:
        analyzer.zs_stats()  # recalcula estadísticas si cambiaron los prompts
    return res


class ChatIn(BaseModel):
    question: str
    findings: list[dict] = []
    similar_cases: list[dict] = []
    history: list[dict] = []


@app.post("/chat")
def chat(body: ChatIn):
    """Asistente RAG para el médico: responde en español citando conocimiento y casos similares."""
    _check_ready()
    from .report.chat import answer
    try:
        return answer(analyzer, body.question, body.findings, body.similar_cases, body.history,
                      timeout_s=settings.llm_timeout_s)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


class ModeUpdate(BaseModel):
    mode: str
    user: str | None = None


@app.put("/config/mode")
def put_mode(body: ModeUpdate):
    try:
        return analyzer.set_mode(body.mode, body.user)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.post("/reindex/knowledge")
def reindex_knowledge():
    _check_ready()
    res = analyzer.index_knowledge()
    stats = analyzer.recompute_zs_stats()
    return {**res, "zero_shot_stats_cases": (stats or {}).get("n", 0), "index": analyzer.store.counts()}


class KnowledgeDoc(BaseModel):
    doc_id: str | None = None
    title: str
    text: str
    finding_key: str | None = None
    source: str | None = None


@app.post("/knowledge")
def add_knowledge(doc: KnowledgeDoc):
    _check_ready()
    doc_id = doc.doc_id or f"subido:{uuid.uuid4().hex[:10]}"
    try:
        return analyzer.add_knowledge_document(doc_id, doc.title, doc.text, doc.finding_key, doc.source)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.get("/knowledge")
def list_knowledge():
    return {"documents": analyzer.store.knowledge_docs()}


class ValidatedCase(BaseModel):
    source_uid: str
    image_path: str
    report_text: str
    impression: str = ""
    labels: list[str] = []


@app.post("/cases")
def add_case(case: ValidatedCase):
    _check_ready()
    try:
        res = analyzer.add_validated_case(case.source_uid, case.image_path, case.report_text, case.impression, case.labels)
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(422, str(e)) from e
    return {**res, "index": analyzer.store.counts()}


class ExplainRequest(BaseModel):
    report_text: str
    finding_ids: list[str] = []


@app.post("/explain")
def explain(req: ExplainRequest = Body(...)):
    return analyzer.explain(req.report_text, req.finding_ids)
