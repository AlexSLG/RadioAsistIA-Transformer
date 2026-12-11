"""Estudios (radiografías), análisis IA, informes con validación por oración y firma; archivos protegidos."""
from __future__ import annotations

import mimetypes
import os

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import AiAnalysis, CaseCandidate, Patient, Report, ReportSentence, Study, User, now
from ..schemas import SentenceUpdate, SignIn, report_out, sentence_out, study_out
from ..security import get_current_user, require_roles
from ..services import apply_triage, audit, get_ai, get_storage, new_study_path, notify, sanitize_image, triage_study

router = APIRouter(prefix="/api")

# job_id -> study_id (trabajos de análisis en curso en el ai-service)
_jobs: dict[str, dict] = {}


def _study_or_404(db: Session, study_id: int) -> Study:
    s = db.get(Study, study_id)
    if not s:
        raise HTTPException(404, "Estudio no encontrado")
    return s


def _check_study_access(user: User, s: Study) -> None:
    if user.rol == "medico" and s.doctor_id != user.id:
        raise HTTPException(403, "El estudio está asignado a otro médico")


def _current_report(db: Session, study_id: int) -> Report | None:
    return db.scalar(select(Report).where(Report.study_id == study_id).order_by(Report.id.desc()))


# ---------------- estudios ----------------
@router.post("/studies", status_code=201)
async def create_study(request: Request, patient_id: int = Form(...), doctor_id: int | None = Form(None),
                       indicacion: str | None = Form(None), image: UploadFile = File(...),
                       db: Session = Depends(get_db), user: User = Depends(require_roles("medico", "asistente"))):
    if not db.get(Patient, patient_id):
        raise HTTPException(404, "Paciente no encontrado")
    if user.rol == "medico":
        doctor_id = user.id
    doc = db.get(User, doctor_id) if doctor_id else None
    if not doc or doc.rol != "medico" or not doc.activo:
        raise HTTPException(422, "Debe asignar el estudio a un médico válido")
    data = await image.read()
    clean, w, h = sanitize_image(data, image.content_type)
    rel = get_storage().save(new_study_path(), clean)
    s = Study(patient_id=patient_id, doctor_id=doc.id, indicacion=indicacion, image_path=rel, image_width=w,
              image_height=h, estado="pendiente", subido_por=user.id)
    db.add(s)
    db.flush()
    triage_study(s, clean)  # marca URGENTE si corresponde (mejor esfuerzo, sin mapas ni LLM)
    db.flush()
    db.refresh(s)
    audit(db, user, "estudio_subido", "study", s.id, {"patient_id": patient_id, "doctor_id": doc.id,
                                                       "urgente": s.urgente}, request)
    return study_out(s)


@router.get("/studies")
def list_studies(estado: str | None = None, patient_id: int | None = None, db: Session = Depends(get_db),
                 user: User = Depends(require_roles("medico", "asistente"))):
    stmt = select(Study).order_by(Study.urgente.desc(), Study.created_at.desc())
    if user.rol == "medico":
        stmt = stmt.where(Study.doctor_id == user.id)
    if estado:
        stmt = stmt.where(Study.estado == estado)
    if patient_id:
        stmt = stmt.where(Study.patient_id == patient_id)
    studies = db.scalars(stmt.limit(200)).all()
    return [study_out(s, _current_report(db, s.id)) for s in studies]


@router.get("/studies/{study_id}")
def get_study(study_id: int, db: Session = Depends(get_db), user: User = Depends(require_roles("medico", "asistente"))):
    s = _study_or_404(db, study_id)
    _check_study_access(user, s)
    return study_out(s, _current_report(db, s.id))


# ---------------- comparación con estudio previo ----------------
def _accepted_findings(r: Report) -> dict[str, str]:
    """Hallazgos validados por el médico en un informe firmado: {finding_id: texto firmado}."""
    out = {}
    for x in r.sentences:
        if x.seccion == "hallazgos" and x.accion in ("aceptada", "editada") and x.finding_id:
            out.setdefault(x.finding_id, x.texto_final or x.texto_ia)
    return out


@router.get("/studies/{study_id}/prior")
def prior_comparison(study_id: int, db: Session = Depends(get_db), user: User = Depends(require_roles("medico"))):
    """Último estudio FIRMADO anterior del mismo paciente y evolución por hallazgo: nuevo / persiste / resuelto."""
    s = _study_or_404(db, study_id)
    _check_study_access(user, s)
    prev = db.scalar(select(Study).where(Study.patient_id == s.patient_id, Study.id != s.id, Study.estado == "firmado",
                                         Study.created_at < s.created_at).order_by(Study.created_at.desc()))
    if not prev:
        return {"prior": None}
    prev_rep = db.scalar(select(Report).where(Report.study_id == prev.id, Report.estado == "firmado")
                         .order_by(Report.firmado_en.desc()))
    if not prev_rep:
        return {"prior": None}
    before = _accepted_findings(prev_rep)
    cur_rep = _current_report(db, s.id)
    names = {f["finding_id"]: f["name"] for f in ((prev_rep.analysis.findings if prev_rep.analysis else []) or [])}
    now_status: dict[str, str] = {}
    source = None
    if cur_rep and cur_rep.estado == "firmado":
        now_status = {k: "presente" for k in _accepted_findings(cur_rep)}
        source = "informe firmado"
    elif cur_rep and cur_rep.analysis:
        for f in cur_rep.analysis.findings:
            names.setdefault(f["finding_id"], f["name"])
            if f["status"] in ("presente", "dudoso"):
                now_status[f["finding_id"]] = f["status"]
        source = "análisis de IA (pendiente de validación)"
    elif s.triaje:
        for f in s.triaje.get("hallazgos", []):
            names.setdefault(f["finding_id"], f["name"])
            now_status[f["finding_id"]] = f["status"]
        source = "triaje de IA"
    if cur_rep and cur_rep.analysis:
        names.update({f["finding_id"]: f["name"] for f in cur_rep.analysis.findings})
    rows = []
    for k in sorted(set(before) | set(now_status), key=lambda x: (x == "normal", names.get(x, x))):
        if k == "normal":
            continue
        b, n = k in before, k in now_status
        rows.append({"finding_id": k, "name": names.get(k, k),
                     "evolucion": "persiste" if (b and n) else ("nuevo" if n else "resuelto"),
                     "previo": before.get(k), "actual": now_status.get(k)})
    heat = (prev_rep.analysis.heatmaps or {}) if prev_rep.analysis else {}
    boxes = (prev_rep.analysis.boxes or {}) if prev_rep.analysis else {}
    return {
        "prior": {"study_id": prev.id, "report_id": prev_rep.id, "fecha": prev.created_at.isoformat(),
                  "firmado_en": prev_rep.firmado_en.isoformat() if prev_rep.firmado_en else None,
                  "medico": prev_rep.doctor.nombre if prev_rep.doctor else None, "image_path": prev.image_path,
                  "impresion": prev_rep.impresion_final, "texto_final": prev_rep.texto_final,
                  "heatmaps": {k: v for k, v in heat.items() if k in before}, "boxes": {k: boxes.get(k) for k in before}},
        "current_source": source,
        "comparison": rows,
        "summary": {e: sum(1 for r in rows if r["evolucion"] == e) for e in ("nuevo", "persiste", "resuelto")},
    }


# ---------------- análisis IA (asíncrono con etapas) ----------------
@router.post("/studies/{study_id}/analyze")
def start_analysis(study_id: int, request: Request, db: Session = Depends(get_db),
                   user: User = Depends(require_roles("medico"))):
    s = _study_or_404(db, study_id)
    _check_study_access(user, s)
    if s.estado == "firmado":
        raise HTTPException(409, "El estudio ya tiene un informe firmado")
    job = get_ai().start_job(get_storage().read(s.image_path))
    _jobs[job["job_id"]] = {"study_id": s.id, "user_id": user.id}
    audit(db, user, "analisis_iniciado", "study", s.id, {"job_id": job["job_id"]}, request)
    return job


def persist_analysis(db: Session, s: Study, result: dict, user_id: int) -> Report:
    """Guarda ai_analyses + informe borrador con sus oraciones (reemplaza un borrador previo)."""
    existing = db.scalar(select(AiAnalysis).where(AiAnalysis.analysis_uid == result["analysis_id"]))
    if existing:
        rep = db.scalar(select(Report).where(Report.analysis_id == existing.id))
        if rep:
            return rep
    for old in db.scalars(select(Report).where(Report.study_id == s.id, Report.estado == "borrador")):
        db.delete(old)
    a = AiAnalysis(study_id=s.id, analysis_uid=result["analysis_id"], model_version=result["model_version"],
                   config_version=result.get("config_version"), device=result.get("device"),
                   findings=result["findings"], heatmaps=result["heatmaps"], boxes=result["boxes"],
                   similar_cases=result["similar_cases"], knowledge=result.get("knowledge", []),
                   generation_mode=result["generation_mode"], llm_info=result.get("llm", {}),
                   inference_mode=result.get("inference_mode"),
                   timings_ms=result["timings_ms"], created_by=user_id)
    db.add(a)
    db.flush()
    r = Report(study_id=s.id, analysis_id=a.id, doctor_id=s.doctor_id, estado="borrador")
    for i, sent in enumerate(result["report"]["sentences"]):
        r.sentences.append(ReportSentence(
            orden=i, sentence_key=sent["sentence_id"], seccion=sent["section"], texto_ia=sent["text"],
            finding_id=sent.get("finding_id"), confianza=sent.get("confidence"), accion="pendiente",
            fuentes={"source_case_ids": sent.get("source_case_ids", []), "knowledge_ids": sent.get("knowledge_ids", [])}))
    db.add(r)
    s.estado = "analizado"
    apply_triage(s, result["findings"], "analisis", result.get("inference_mode"))
    db.commit()
    db.refresh(r)
    return r


@router.get("/studies/{study_id}/analyze/{job_id}")
def analysis_status(study_id: int, job_id: str, request: Request, db: Session = Depends(get_db),
                    user: User = Depends(require_roles("medico"))):
    s = _study_or_404(db, study_id)
    _check_study_access(user, s)
    meta = _jobs.get(job_id)
    if meta and meta["study_id"] != s.id:
        raise HTTPException(404, "Trabajo no corresponde al estudio")
    job = get_ai().job(job_id)
    out = {k: job.get(k) for k in ("job_id", "status", "stage", "stage_index", "stages", "error")}
    if job.get("status") == "completado" and job.get("result"):
        r = persist_analysis(db, s, job["result"], user.id)
        out["report_id"] = r.id
        if meta and not meta.get("audited"):
            meta["audited"] = True
            audit(db, user, "analisis_completado", "report", r.id,
                  {"modo": job["result"]["generation_mode"], "tiempos": job["result"]["timings_ms"]}, request)
    return out


# ---------------- informes ----------------
@router.get("/reports")
def list_reports(estado: str | None = None, db: Session = Depends(get_db), user: User = Depends(require_roles("medico"))):
    stmt = select(Report).where(Report.doctor_id == user.id).order_by(Report.created_at.desc())
    if estado:
        stmt = stmt.where(Report.estado == estado)
    return [report_out(r, include_analysis=False) for r in db.scalars(stmt.limit(100))]


def _report_for_doctor(db: Session, report_id: int, user: User) -> Report:
    r = db.get(Report, report_id)
    if not r:
        raise HTTPException(404, "Informe no encontrado")
    if r.doctor_id != user.id:
        raise HTTPException(403, "Solo el médico asignado puede ver o modificar este informe")
    return r


@router.get("/reports/{report_id}")
def get_report(report_id: int, request: Request, db: Session = Depends(get_db), user: User = Depends(require_roles("medico"))):
    r = _report_for_doctor(db, report_id, user)
    audit(db, user, "informe_visto", "report", r.id, None, request)
    return report_out(r)


@router.patch("/reports/{report_id}/sentences/{sentence_id}")
def review_sentence(report_id: int, sentence_id: int, body: SentenceUpdate, request: Request,
                    db: Session = Depends(get_db), user: User = Depends(require_roles("medico"))):
    r = _report_for_doctor(db, report_id, user)
    if r.estado == "firmado":
        raise HTTPException(409, "El informe ya está firmado y no puede modificarse")
    sent = next((x for x in r.sentences if x.id == sentence_id), None)
    if not sent:
        raise HTTPException(404, "Oración no encontrada")
    if body.accion == "editada":
        txt = (body.texto_final or "").strip()
        if not txt:
            raise HTTPException(422, "El texto editado no puede estar vacío")
        sent.texto_final = txt
    elif body.accion == "aceptada":
        sent.texto_final = sent.texto_ia
    elif body.accion == "rechazada":
        sent.texto_final = None
    else:
        sent.texto_final = None
    sent.accion = body.accion
    sent.revisado_en = now() if body.accion != "pendiente" else None
    audit(db, user, f"oracion_{body.accion}", "report_sentence", sent.id,
          {"report_id": r.id, "finding_id": sent.finding_id, "texto_ia": sent.texto_ia, "texto_final": sent.texto_final},
          request)
    return sentence_out(sent)


def build_final_text(r: Report) -> tuple[str, str]:
    titles = {"tecnica": "Técnica", "hallazgos": "Hallazgos", "impresion": "Impresión"}
    parts, impresion = [], []
    for sec in ("tecnica", "hallazgos", "impresion"):
        texts = [s.texto_final for s in r.sentences if s.seccion == sec and s.accion in ("aceptada", "editada") and s.texto_final]
        if texts:
            parts.append(f"{titles[sec]}: " + " ".join(texts))
        if sec == "impresion":
            impresion = texts
    return "\n".join(parts), " ".join(impresion)


@router.post("/reports/{report_id}/sign")
def sign_report(report_id: int, body: SignIn, request: Request, db: Session = Depends(get_db),
                user: User = Depends(require_roles("medico"))):
    r = _report_for_doctor(db, report_id, user)
    if r.estado == "firmado":
        raise HTTPException(409, "El informe ya está firmado")
    pend = [s.sentence_key for s in r.sentences if s.accion == "pendiente"]
    if pend:
        raise HTTPException(422, f"Faltan revisar {len(pend)} oración(es) antes de firmar")
    if not any(s.accion in ("aceptada", "editada") and s.seccion == "hallazgos" for s in r.sentences) and \
            not any(s.accion in ("aceptada", "editada") and s.seccion == "impresion" for s in r.sentences):
        raise HTTPException(422, "El informe debe conservar al menos un hallazgo o la impresión")
    r.texto_final, r.impresion_final = build_final_text(r)
    r.estado = "firmado"
    r.firmado_en = now()
    r.study.estado = "firmado"
    if body.proponer_caso and not db.scalar(select(CaseCandidate).where(CaseCandidate.report_id == r.id)):
        db.add(CaseCandidate(report_id=r.id, estado="propuesto", propuesto_por=user.id))
    stats = {}
    for s in r.sentences:
        stats[s.accion] = stats.get(s.accion, 0) + 1
    pacientes = db.scalars(select(User.id).where(User.patient_id == r.study.patient_id, User.activo.is_(True))).all()
    notify(db, pacientes, "informe_firmado", "Nuevo informe disponible",
           f"Su informe de {r.study.modalidad.lower()} fue revisado y firmado por {user.nombre}. "
           "Puede verlo y descargarlo en «Mi historia».", "/paciente")
    audit(db, user, "informe_firmado", "report", r.id, {"feedback": stats, "propuesto_como_caso": body.proponer_caso},
          request)
    db.refresh(r)
    return report_out(r)


@router.post("/reports/{report_id}/chat")
def report_chat(report_id: int, body: dict, request: Request, db: Session = Depends(get_db),
                user: User = Depends(require_roles("medico"))):
    """Asistente RAG del médico sobre el análisis de este informe (no modifica el informe)."""
    r = _report_for_doctor(db, report_id, user)
    q = str(body.get("question") or "").strip()
    if len(q) < 3:
        raise HTTPException(422, "Escriba una pregunta de al menos 3 caracteres")
    hist = [h for h in (body.get("history") or []) if isinstance(h, dict)][-6:]
    a = r.analysis
    res = get_ai().chat({"question": q[:600], "findings": a.findings if a else [],
                         "similar_cases": a.similar_cases if a else [], "history": hist})
    audit(db, user, "chat_consulta", "report", r.id, {"pregunta": q[:200], "modo": res.get("mode")}, request)
    return res


def pdf_response(r: Report, for_patient: bool) -> Response:
    from ..pdf import build_pdf, report_code
    if r.estado != "firmado":
        raise HTTPException(409, "Solo se puede exportar a PDF un informe firmado")
    data = build_pdf(r, get_storage().read, for_patient=for_patient)
    return Response(data, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="informe_{report_code(r)}.pdf"',
                             "Cache-Control": "no-store"})


@router.get("/reports/{report_id}/pdf")
def report_pdf(report_id: int, request: Request, db: Session = Depends(get_db),
               user: User = Depends(require_roles("medico"))):
    r = _report_for_doctor(db, report_id, user)
    resp = pdf_response(r, for_patient=False)
    audit(db, user, "pdf_descargado", "report", r.id, None, request)
    return resp


# ---------------- archivos protegidos (imágenes, mapas, miniaturas RAG) ----------------
@router.get("/files/{path:path}")
def get_file(path: str, request: Request, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    path = path.lstrip("/")
    top = path.split("/", 1)[0]
    allowed = False
    if top == "rag":
        allowed = user.rol in ("medico", "admin")
    elif top == "studies":
        if user.rol in ("medico", "asistente", "admin"):
            allowed = True
        elif user.rol == "paciente":
            s = db.scalar(select(Study).where(Study.image_path == path))
            allowed = bool(s and s.patient_id == user.patient_id and s.estado == "firmado")
    elif top == "heatmaps":
        if user.rol == "medico":
            allowed = True
        elif user.rol == "paciente":
            parts = path.split("/")
            if len(parts) == 3:
                a = db.scalar(select(AiAnalysis).where(AiAnalysis.analysis_uid == parts[1]))
                r = db.scalar(select(Report).where(Report.analysis_id == a.id)) if a else None
                finding = os.path.splitext(parts[2])[0]
                allowed = bool(r and r.estado == "firmado" and r.study.patient_id == user.patient_id and any(
                    s.finding_id == finding and s.accion in ("aceptada", "editada") for s in r.sentences))
    if not allowed:
        raise HTTPException(403, "No tiene acceso a este archivo")
    st = get_storage()
    if not st.exists(path):
        raise HTTPException(404, "Archivo no encontrado")
    media = mimetypes.guess_type(path)[0] or "application/octet-stream"
    return FileResponse(st.path(path), media_type=media, headers={"Cache-Control": "private, max-age=3600"})
