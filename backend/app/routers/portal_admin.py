"""Portal del paciente (solo sus datos y solo informes firmados) y panel del Administrador."""
from __future__ import annotations

import datetime as dt

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import Appointment, AuditLog, CaseCandidate, Encounter, Patient, Report, ReportSentence, Study, User, now
from ..schemas import CandidateReview, ConfigIn, appointment_out, encounter_out, iso, patient_out
from ..security import get_current_user, require_roles
from ..services import audit, get_ai

router = APIRouter(prefix="/api")


# =====================================================================
# Paciente: nunca ve resultados de IA sin la firma del médico
# =====================================================================
def _patient_id(user: User) -> int:
    if not user.patient_id:
        raise HTTPException(403, "Su usuario no está vinculado a una ficha de paciente")
    return user.patient_id


def _patient_report_view(r: Report) -> dict:
    """Vista del paciente: solo texto firmado y mapas de oraciones aceptadas/editadas."""
    accepted = [s for s in r.sentences if s.accion in ("aceptada", "editada")]
    heatmaps, boxes = {}, {}
    if r.analysis:
        for s in accepted:
            if s.finding_id and s.finding_id in (r.analysis.heatmaps or {}):
                heatmaps[s.finding_id] = r.analysis.heatmaps[s.finding_id]
                boxes[s.finding_id] = (r.analysis.boxes or {}).get(s.finding_id)
    names = {f["finding_id"]: f["name"] for f in (r.analysis.findings if r.analysis else [])}
    return {
        "id": r.id, "firmado_en": iso(r.firmado_en), "medico": r.doctor.nombre if r.doctor else None,
        "medico_colegiatura": r.doctor.colegiatura if r.doctor else None,
        "modalidad": r.study.modalidad, "fecha_estudio": iso(r.study.created_at), "image_path": r.study.image_path,
        "texto_final": r.texto_final, "impresion_final": r.impresion_final,
        "oraciones": [{"id": s.id, "seccion": s.seccion, "texto": s.texto_final, "finding_id": s.finding_id,
                       "hallazgo": names.get(s.finding_id)} for s in accepted],
        "heatmaps": heatmaps, "boxes": boxes,
        "explicacion_paciente": r.explicacion_paciente, "explicacion_modo": r.explicacion_modo,
    }


def _signed_reports(db: Session, patient_id: int) -> list[Report]:
    return db.scalars(select(Report).join(Study, Report.study_id == Study.id)
                      .where(Study.patient_id == patient_id, Report.estado == "firmado")
                      .order_by(Report.firmado_en.desc())).all()


@router.get("/portal/me")
def portal_me(db: Session = Depends(get_db), user: User = Depends(require_roles("paciente"))):
    p = db.get(Patient, _patient_id(user))
    return patient_out(p)


@router.get("/portal/reports")
def portal_reports(request: Request, db: Session = Depends(get_db), user: User = Depends(require_roles("paciente"))):
    pid = _patient_id(user)
    audit(db, user, "portal_informes_vistos", "patient", pid, None, request)
    return [_patient_report_view(r) for r in _signed_reports(db, pid)]


@router.get("/portal/reports/{report_id}")
def portal_report(report_id: int, db: Session = Depends(get_db), user: User = Depends(require_roles("paciente"))):
    pid = _patient_id(user)
    r = db.get(Report, report_id)
    if not r or r.estado != "firmado" or r.study.patient_id != pid:
        raise HTTPException(404, "Informe no encontrado")
    return _patient_report_view(r)


@router.post("/portal/reports/{report_id}/explain")
def portal_explain(report_id: int, request: Request, db: Session = Depends(get_db),
                   user: User = Depends(require_roles("paciente"))):
    """Explicación en lenguaje sencillo, generada SOLO a partir del informe firmado (nunca del borrador)."""
    pid = _patient_id(user)
    r = db.get(Report, report_id)
    if not r or r.estado != "firmado" or r.study.patient_id != pid:
        raise HTTPException(404, "Informe no encontrado")
    if not r.explicacion_paciente:
        findings = sorted({s.finding_id for s in r.sentences if s.finding_id and s.accion in ("aceptada", "editada")})
        res = get_ai().explain(r.texto_final or "", findings)
        r.explicacion_paciente, r.explicacion_modo = res["text"], res["mode"]
        audit(db, user, "explicacion_generada", "report", r.id, {"modo": res["mode"]}, request)
    return {"text": r.explicacion_paciente, "mode": r.explicacion_modo}


@router.get("/portal/reports/{report_id}/pdf")
def portal_report_pdf(report_id: int, request: Request, db: Session = Depends(get_db),
                      user: User = Depends(require_roles("paciente"))):
    from .studies import pdf_response
    r = db.get(Report, report_id)
    if not r or r.estado != "firmado" or r.study.patient_id != _patient_id(user):
        raise HTTPException(404, "Informe no encontrado")
    resp = pdf_response(r, for_patient=True)
    audit(db, user, "pdf_descargado", "report", r.id, {"portal": True}, request)
    return resp


@router.get("/portal/appointments")
def portal_appointments(db: Session = Depends(get_db), user: User = Depends(require_roles("paciente"))):
    pid = _patient_id(user)
    appts = db.scalars(select(Appointment).where(Appointment.patient_id == pid).order_by(Appointment.fecha_hora)).all()
    t = now()
    return {"proximas": [appointment_out(a) for a in appts if a.fecha_hora >= t and a.estado != "cancelada"],
            "pasadas": [appointment_out(a) for a in reversed(appts) if a.fecha_hora < t or a.estado == "cancelada"]}


@router.get("/portal/encounters")
def portal_encounters(db: Session = Depends(get_db), user: User = Depends(require_roles("paciente"))):
    pid = _patient_id(user)
    encs = db.scalars(select(Encounter).where(Encounter.patient_id == pid).order_by(Encounter.fecha.desc())).all()
    # El paciente ve sus indicaciones y el motivo; el examen físico detallado queda para el médico.
    return [{k: v for k, v in encounter_out(e).items() if k != "examen"} for e in encs]


# =====================================================================
# Administrador: estado y mantenimiento del modelo
# =====================================================================
@router.get("/admin/model/status")
def model_status(db: Session = Depends(get_db), _: User = Depends(require_roles("admin"))):
    ai = get_ai()
    health = ai.health()
    info = None
    try:
        info = ai.model_info()
    except HTTPException as e:
        info = {"error": e.detail}
    return {"health": health, "info": info}


@router.get("/admin/model/config")
def get_model_config(_: User = Depends(require_roles("admin"))):
    return get_ai().get_config()


@router.put("/admin/model/config")
def put_model_config(body: ConfigIn, request: Request, db: Session = Depends(get_db),
                     admin: User = Depends(require_roles("admin"))):
    res = get_ai().put_config(body.config, admin.email, body.comment)
    audit(db, admin, "config_modelo_actualizada", "model_config", res.get("version"), {"comentario": body.comment}, request)
    return res


@router.put("/admin/model/mode")
def put_model_mode(body: dict, request: Request, db: Session = Depends(get_db),
                   admin: User = Depends(require_roles("admin"))):
    mode = str(body.get("mode") or "")
    if mode not in ("zero_shot", "zero_shot_rag", "probe", "ensemble"):
        raise HTTPException(422, "Modo de inferencia no válido")
    res = get_ai().set_mode(mode, admin.email)
    audit(db, admin, "modo_inferencia_cambiado", "model_config", res.get("version"), {"modo": mode}, request)
    return res


@router.post("/admin/model/reindex")
def reindex(request: Request, db: Session = Depends(get_db), admin: User = Depends(require_roles("admin"))):
    res = get_ai().reindex()
    audit(db, admin, "reindexado", "rag", None, res, request)
    return res


@router.get("/admin/knowledge")
def list_knowledge(_: User = Depends(require_roles("admin"))):
    return get_ai().list_knowledge()


@router.post("/admin/knowledge")
async def upload_knowledge(request: Request, file: UploadFile = File(...), title: str | None = Form(None),
                           finding_key: str | None = Form(None), source: str | None = Form(None),
                           db: Session = Depends(get_db), admin: User = Depends(require_roles("admin"))):
    name = file.filename or "documento.txt"
    if not name.lower().endswith((".md", ".txt")):
        raise HTTPException(415, "Solo se aceptan documentos .md o .txt")
    raw = await file.read()
    if len(raw) > 1_000_000:
        raise HTTPException(413, "El documento supera 1 MB")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    res = get_ai().add_knowledge(title or name.rsplit(".", 1)[0], text, finding_key or None,
                                 source or f"Subido por {admin.nombre}")
    audit(db, admin, "conocimiento_subido", "rag_knowledge", res.get("doc_id"), {"archivo": name, **res}, request)
    return res


@router.get("/admin/candidates")
def list_candidates(estado: str | None = None, db: Session = Depends(get_db), _: User = Depends(require_roles("admin"))):
    stmt = select(CaseCandidate).order_by(CaseCandidate.created_at.desc())
    if estado:
        stmt = stmt.where(CaseCandidate.estado == estado)
    out = []
    for c in db.scalars(stmt):
        r = c.report
        out.append({"id": c.id, "estado": c.estado, "comentario": c.comentario, "created_at": iso(c.created_at),
                    "revisado_en": iso(c.revisado_en), "report_id": r.id, "firmado_en": iso(r.firmado_en),
                    "medico": r.doctor.nombre, "texto_final": r.texto_final, "impresion_final": r.impresion_final,
                    "image_path": r.study.image_path,
                    "hallazgos": sorted({s.finding_id for s in r.sentences
                                         if s.finding_id and s.accion in ("aceptada", "editada")})})
    return out


def _review(db, cid, admin, estado, comentario):
    c = db.get(CaseCandidate, cid)
    if not c:
        raise HTTPException(404, "Candidato no encontrado")
    if c.estado != "propuesto":
        raise HTTPException(409, "El candidato ya fue revisado")
    c.estado, c.revisado_por, c.revisado_en, c.comentario = estado, admin.id, now(), comentario
    return c


@router.post("/admin/candidates/{cid}/approve")
def approve_candidate(cid: int, body: CandidateReview, request: Request, db: Session = Depends(get_db),
                      admin: User = Depends(require_roles("admin"))):
    c = db.get(CaseCandidate, cid)
    if not c:
        raise HTTPException(404, "Candidato no encontrado")
    r = c.report
    labels = sorted({s.finding_id for s in r.sentences if s.finding_id and s.accion in ("aceptada", "editada")})
    labels = [l for l in labels if l != "normal"] or ["normal"]
    res = get_ai().add_case({"source_uid": f"radioasist_report_{r.id}", "image_path": r.study.image_path,
                             "report_text": r.texto_final or "", "impression": r.impresion_final or "", "labels": labels})
    _review(db, cid, admin, "aprobado", body.comentario)
    audit(db, admin, "caso_aprobado_indexado", "case_candidate", cid, {"labels": labels, "index": res.get("index")}, request)
    return {"ok": True, **res}


@router.post("/admin/candidates/{cid}/reject")
def reject_candidate(cid: int, body: CandidateReview, request: Request, db: Session = Depends(get_db),
                     admin: User = Depends(require_roles("admin"))):
    _review(db, cid, admin, "rechazado", body.comentario)
    audit(db, admin, "caso_rechazado", "case_candidate", cid, {"comentario": body.comentario}, request)
    return {"ok": True}


@router.get("/admin/feedback-stats")
def feedback_stats(db: Session = Depends(get_db), _: User = Depends(require_roles("admin"))):
    rows = db.execute(select(ReportSentence.finding_id, ReportSentence.accion, func.count())
                      .join(Report, Report.id == ReportSentence.report_id)
                      .where(Report.estado == "firmado")
                      .group_by(ReportSentence.finding_id, ReportSentence.accion)).all()
    by: dict[str, dict] = {}
    for fid, accion, n in rows:
        key = fid or "(sin hallazgo: técnica/impresión)"
        d = by.setdefault(key, {"finding_id": key, "aceptada": 0, "editada": 0, "rechazada": 0, "total": 0})
        if accion in d:
            d[accion] += n
        d["total"] += n
    items = sorted(by.values(), key=lambda d: -d["total"])
    for d in items:
        t = d["total"] or 1
        d.update({f"tasa_{k}": round(d[k] / t, 3) for k in ("aceptada", "editada", "rechazada")})
    totals = {k: sum(d[k] for d in items) for k in ("aceptada", "editada", "rechazada", "total")}
    signed = db.scalar(select(func.count()).select_from(Report).where(Report.estado == "firmado")) or 0
    return {"por_hallazgo": items, "totales": totals, "informes_firmados": signed}


@router.get("/admin/audit")
def audit_log(limit: int = Query(200, le=1000), accion: str | None = None, user_email: str | None = None,
              db: Session = Depends(get_db), _: User = Depends(require_roles("admin"))):
    stmt = select(AuditLog).order_by(AuditLog.created_at.desc()).limit(limit)
    if accion:
        stmt = stmt.where(AuditLog.accion == accion)
    if user_email:
        stmt = stmt.where(AuditLog.user_email.ilike(f"%{user_email}%"))
    return [{"id": a.id, "fecha": iso(a.created_at), "usuario": a.user_email, "rol": a.rol, "accion": a.accion,
             "entidad": a.entidad, "entidad_id": a.entidad_id, "detalle": a.detalle, "ip": a.ip}
            for a in db.scalars(stmt)]


# =====================================================================
# Acerca del modelo (cualquier usuario autenticado)
# =====================================================================
@router.get("/about")
def about(_: User = Depends(get_current_user)):
    ai = get_ai()
    try:
        info = ai.model_info()
    except HTTPException as e:
        info = {"error": e.detail}
    return {"info": info, "generated_at": dt.datetime.now(dt.timezone.utc).isoformat()}
