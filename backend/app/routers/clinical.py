"""Pacientes, citas, consultas (historia clínica) y tableros por rol."""
from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import Appointment, Encounter, Patient, Report, Study, User
from ..schemas import (AppointmentIn, AppointmentUpdate, EncounterIn, PatientIn, PatientUpdate, appointment_out,
                       encounter_out, patient_out, report_out, study_out)
from ..security import require_roles
from ..services import audit, notify

router = APIRouter(prefix="/api")
TZ = ZoneInfo("America/Lima")


def localize(d: dt.datetime) -> dt.datetime:
    return d.replace(tzinfo=TZ) if d.tzinfo is None else d


def day_range(day: dt.date) -> tuple[dt.datetime, dt.datetime]:
    start = dt.datetime.combine(day, dt.time.min, tzinfo=TZ)
    return start, start + dt.timedelta(days=1)


def today() -> dt.date:
    return dt.datetime.now(TZ).date()


# ---------------- pacientes ----------------
@router.get("/patients")
def list_patients(q: str | None = None, db: Session = Depends(get_db),
                  _: User = Depends(require_roles("medico", "asistente"))):
    stmt = select(Patient).order_by(Patient.apellidos, Patient.nombres)
    if q:
        like = f"%{q.strip()}%"
        stmt = stmt.where(or_(Patient.nombres.ilike(like), Patient.apellidos.ilike(like), Patient.dni.ilike(like),
                              func.concat(Patient.nombres, " ", Patient.apellidos).ilike(like)))
    patients = db.scalars(stmt.limit(200)).all()
    counts = dict(db.execute(select(Study.patient_id, func.count()).group_by(Study.patient_id)).all())
    out = []
    for p in patients:
        d = patient_out(p, full=False)
        d["estudios"] = counts.get(p.id, 0)
        out.append(d)
    return out


@router.post("/patients", status_code=201)
def create_patient(body: PatientIn, request: Request, db: Session = Depends(get_db),
                   user: User = Depends(require_roles("medico", "asistente"))):
    if db.scalar(select(Patient).where(Patient.dni == body.dni)):
        raise HTTPException(409, "Ya existe un paciente con ese DNI")
    p = Patient(**body.model_dump(), created_by=user.id)
    db.add(p)
    db.flush()
    audit(db, user, "paciente_creado", "patient", p.id, {"dni": p.dni}, request)
    return patient_out(p)


@router.get("/patients/{patient_id}")
def get_patient(patient_id: int, request: Request, db: Session = Depends(get_db),
                user: User = Depends(require_roles("medico", "asistente"))):
    p = db.get(Patient, patient_id)
    if not p:
        raise HTTPException(404, "Paciente no encontrado")
    d = patient_out(p)
    appts = db.scalars(select(Appointment).where(Appointment.patient_id == p.id)
                       .order_by(Appointment.fecha_hora.desc()).limit(30)).all()
    d["citas"] = [appointment_out(a) for a in appts]
    studies = db.scalars(select(Study).where(Study.patient_id == p.id).order_by(Study.created_at.desc())).all()
    reports = {r.study_id: r for r in db.scalars(select(Report).where(Report.study_id.in_([s.id for s in studies])))} if studies else {}
    d["estudios"] = [study_out(s, reports.get(s.id)) for s in studies]
    if user.rol == "medico":
        # Información clínica: solo el médico.
        encs = db.scalars(select(Encounter).where(Encounter.patient_id == p.id).order_by(Encounter.fecha.desc())).all()
        d["consultas"] = [encounter_out(e) for e in encs]
        d["informes"] = [report_out(r, include_analysis=False) for r in reports.values() if r.estado == "firmado"]
    audit(db, user, "paciente_visto", "patient", p.id, None, request)
    return d


@router.patch("/patients/{patient_id}")
def update_patient(patient_id: int, body: PatientUpdate, request: Request, db: Session = Depends(get_db),
                   user: User = Depends(require_roles("medico", "asistente"))):
    p = db.get(Patient, patient_id)
    if not p:
        raise HTTPException(404, "Paciente no encontrado")
    data = body.model_dump(exclude_unset=True)
    if "dni" in data and data["dni"] != p.dni and db.scalar(select(Patient).where(Patient.dni == data["dni"])):
        raise HTTPException(409, "Ya existe un paciente con ese DNI")
    for k, v in data.items():
        setattr(p, k, v)
    audit(db, user, "paciente_editado", "patient", p.id, {"campos": list(data)}, request)
    return patient_out(p)


# ---------------- citas ----------------
@router.get("/appointments")
def list_appointments(date: dt.date | None = None, days: int = Query(1, ge=1, le=31), doctor_id: int | None = None,
                      patient_id: int | None = None, db: Session = Depends(get_db),
                      user: User = Depends(require_roles("medico", "asistente"))):
    start, _ = day_range(date or today())
    end = start + dt.timedelta(days=days)
    stmt = select(Appointment).where(Appointment.fecha_hora >= start, Appointment.fecha_hora < end)
    if user.rol == "medico":
        stmt = stmt.where(Appointment.doctor_id == user.id)
    elif doctor_id:
        stmt = stmt.where(Appointment.doctor_id == doctor_id)
    if patient_id:
        stmt = stmt.where(Appointment.patient_id == patient_id)
    return [appointment_out(a) for a in db.scalars(stmt.order_by(Appointment.fecha_hora))]


@router.post("/appointments", status_code=201)
def create_appointment(body: AppointmentIn, request: Request, db: Session = Depends(get_db),
                       user: User = Depends(require_roles("asistente", "medico"))):
    if not db.get(Patient, body.patient_id):
        raise HTTPException(404, "Paciente no encontrado")
    doc = db.get(User, body.doctor_id)
    if not doc or doc.rol != "medico" or not doc.activo:
        raise HTTPException(422, "El médico seleccionado no es válido")
    fh = localize(body.fecha_hora)
    clash = db.scalar(select(Appointment).where(
        Appointment.doctor_id == body.doctor_id, Appointment.fecha_hora == fh, Appointment.estado != "cancelada"))
    if clash:
        raise HTTPException(409, "El médico ya tiene una cita en ese horario")
    a = Appointment(**{**body.model_dump(), "fecha_hora": fh}, creado_por=user.id)
    db.add(a)
    db.flush()
    db.refresh(a)
    audit(db, user, "cita_creada", "appointment", a.id, {"patient_id": a.patient_id}, request)
    return appointment_out(a)


@router.patch("/appointments/{appointment_id}")
def update_appointment(appointment_id: int, body: AppointmentUpdate, request: Request, db: Session = Depends(get_db),
                       user: User = Depends(require_roles("asistente", "medico"))):
    a = db.get(Appointment, appointment_id)
    if not a:
        raise HTTPException(404, "Cita no encontrada")
    if user.rol == "medico" and a.doctor_id != user.id:
        raise HTTPException(403, "Solo puede modificar sus propias citas")
    data = body.model_dump(exclude_unset=True)
    if "fecha_hora" in data and data["fecha_hora"]:
        data["fecha_hora"] = localize(data["fecha_hora"])
    prev_state = a.estado
    for k, v in data.items():
        setattr(a, k, v)
    if data.get("estado") == "atendida" and prev_state != "atendida":
        asistentes = db.scalars(select(User.id).where(User.rol == "asistente", User.activo.is_(True))).all()
        hora = a.fecha_hora.astimezone(TZ).strftime("%d/%m %H:%M") if a.fecha_hora else ""
        notify(db, [x for x in asistentes if x != user.id], "cita_atendida",
               f"Cita atendida: {a.patient.nombres} {a.patient.apellidos}",
               f"{a.doctor.nombre if a.doctor else 'El médico'} marcó como atendida la cita de las {hora} ({a.motivo}).",
               f"/asistente/pacientes/{a.patient_id}")
    audit(db, user, "cita_editada", "appointment", a.id, {k: str(v) for k, v in data.items()}, request)
    return appointment_out(a)


# ---------------- consultas (historia clínica) ----------------
@router.post("/encounters", status_code=201)
def create_encounter(body: EncounterIn, request: Request, db: Session = Depends(get_db),
                     user: User = Depends(require_roles("medico"))):
    if not db.get(Patient, body.patient_id):
        raise HTTPException(404, "Paciente no encontrado")
    e = Encounter(**body.model_dump(), doctor_id=user.id)
    db.add(e)
    if body.appointment_id:
        a = db.get(Appointment, body.appointment_id)
        if a and a.doctor_id == user.id:
            a.estado = "atendida"
    db.flush()
    db.refresh(e)
    audit(db, user, "consulta_registrada", "encounter", e.id, {"patient_id": e.patient_id}, request)
    return encounter_out(e)


@router.get("/patients/{patient_id}/encounters")
def list_encounters(patient_id: int, db: Session = Depends(get_db), _: User = Depends(require_roles("medico"))):
    return [encounter_out(e) for e in db.scalars(
        select(Encounter).where(Encounter.patient_id == patient_id).order_by(Encounter.fecha.desc()))]


# ---------------- tableros ----------------
@router.get("/dashboard/medico")
def dashboard_medico(db: Session = Depends(get_db), user: User = Depends(require_roles("medico"))):
    start, end = day_range(today())
    citas = db.scalars(select(Appointment).where(Appointment.doctor_id == user.id, Appointment.fecha_hora >= start,
                                                 Appointment.fecha_hora < end).order_by(Appointment.fecha_hora)).all()
    pendientes = db.scalars(select(Study).where(Study.doctor_id == user.id, Study.estado == "pendiente")
                            .order_by(Study.urgente.desc(), Study.created_at)).all()
    borradores = db.scalars(select(Report).join(Study, Report.study_id == Study.id)
                            .where(Report.doctor_id == user.id, Report.estado == "borrador")
                            .order_by(Study.urgente.desc(), Report.created_at.desc())).all()
    firmados_hoy = db.scalar(select(func.count()).select_from(Report).where(
        Report.doctor_id == user.id, Report.estado == "firmado", Report.firmado_en >= start)) or 0
    return {
        "citas_hoy": [appointment_out(a) for a in citas],
        "estudios_pendientes": [study_out(s) for s in pendientes],
        "informes_por_firmar": [{"id": r.id, "study_id": r.study_id, "created_at": r.created_at.isoformat(),
                                 "paciente": f"{r.study.patient.nombres} {r.study.patient.apellidos}",
                                 "urgente": r.study.urgente, "hallazgos_urgentes": r.study.hallazgos_urgentes or [],
                                 "pendientes": sum(1 for s in r.sentences if s.accion == "pendiente"),
                                 "total": len(r.sentences)} for r in borradores],
        "resumen": {"citas_hoy": len(citas), "pendientes": len(pendientes), "por_firmar": len(borradores),
                    "firmados_hoy": firmados_hoy,
                    "urgentes": sum(1 for x in pendientes if x.urgente) + sum(1 for r in borradores if r.study.urgente)},
    }


@router.get("/dashboard/asistente")
def dashboard_asistente(db: Session = Depends(get_db), _: User = Depends(require_roles("asistente"))):
    start, end = day_range(today())
    citas = db.scalars(select(Appointment).where(Appointment.fecha_hora >= start, Appointment.fecha_hora < end)
                       .order_by(Appointment.fecha_hora)).all()
    by_state = {}
    for a in citas:
        by_state[a.estado] = by_state.get(a.estado, 0) + 1
    return {"citas_hoy": [appointment_out(a) for a in citas], "por_estado": by_state,
            "pacientes": db.scalar(select(func.count()).select_from(Patient)) or 0,
            "estudios_pendientes": db.scalar(select(func.count()).select_from(Study).where(Study.estado == "pendiente")) or 0,
            "estudios_urgentes": db.scalar(select(func.count()).select_from(Study).where(
                Study.estado != "firmado", Study.urgente.is_(True))) or 0}
