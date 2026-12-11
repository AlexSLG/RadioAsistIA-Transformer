"""Esquemas de entrada (Pydantic v2) y serializadores de salida."""
from __future__ import annotations

import datetime as dt
from typing import Literal

from pydantic import BaseModel, EmailStr, Field, field_validator

from .models import Appointment, Encounter, Patient, Report, ReportSentence, Study, User

Rol = Literal["medico", "asistente", "paciente", "admin"]


# ---------------- entradas ----------------
class LoginIn(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=200)


class UserCreate(BaseModel):
    nombre: str = Field(min_length=3, max_length=160)
    email: EmailStr
    rol: Rol
    password: str = Field(min_length=8, max_length=200)
    patient_id: int | None = None
    especialidad: str | None = None
    colegiatura: str | None = None


class UserUpdate(BaseModel):
    nombre: str | None = Field(default=None, min_length=3, max_length=160)
    rol: Rol | None = None
    activo: bool | None = None
    patient_id: int | None = None
    especialidad: str | None = None
    colegiatura: str | None = None


class PasswordReset(BaseModel):
    password: str | None = Field(default=None, min_length=8, max_length=200)


class PatientIn(BaseModel):
    dni: str = Field(min_length=8, max_length=12, pattern=r"^[0-9A-Za-z-]+$")
    nombres: str = Field(min_length=2, max_length=120)
    apellidos: str = Field(min_length=2, max_length=120)
    fecha_nacimiento: dt.date | None = None
    sexo: Literal["F", "M", "X"] | None = None
    telefono: str | None = Field(default=None, max_length=30)
    email: EmailStr | None = None
    direccion: str | None = Field(default=None, max_length=250)
    alergias: str | None = None
    antecedentes: str | None = None

    @field_validator("email", mode="before")
    @classmethod
    def empty_email(cls, v):
        return v or None


class PatientUpdate(PatientIn):
    dni: str | None = Field(default=None, min_length=8, max_length=12)
    nombres: str | None = Field(default=None, min_length=2, max_length=120)
    apellidos: str | None = Field(default=None, min_length=2, max_length=120)


class AppointmentIn(BaseModel):
    patient_id: int
    doctor_id: int
    fecha_hora: dt.datetime
    duracion_min: int = Field(default=20, ge=5, le=180)
    motivo: str = Field(min_length=3, max_length=250)
    estado: Literal["programada", "en_espera", "atendida", "cancelada"] = "programada"
    notas: str | None = None


class AppointmentUpdate(BaseModel):
    fecha_hora: dt.datetime | None = None
    doctor_id: int | None = None
    motivo: str | None = Field(default=None, min_length=3, max_length=250)
    estado: Literal["programada", "en_espera", "atendida", "cancelada"] | None = None
    notas: str | None = None


class EncounterIn(BaseModel):
    patient_id: int
    appointment_id: int | None = None
    motivo: str = Field(min_length=3, max_length=250)
    examen: str | None = None
    diagnostico: str | None = None
    indicaciones: str | None = None


class SentenceUpdate(BaseModel):
    accion: Literal["aceptada", "editada", "rechazada", "pendiente"]
    texto_final: str | None = Field(default=None, max_length=1000)


class SignIn(BaseModel):
    proponer_caso: bool = False


class CandidateReview(BaseModel):
    comentario: str | None = None


class ConfigIn(BaseModel):
    config: dict
    comment: str | None = None


# ---------------- salidas ----------------
def iso(d):
    return d.isoformat() if d else None


def user_out(u: User) -> dict:
    return {"id": u.id, "nombre": u.nombre, "email": u.email, "rol": u.rol, "activo": u.activo,
            "patient_id": u.patient_id, "especialidad": u.especialidad, "colegiatura": u.colegiatura,
            "created_at": iso(u.created_at), "last_login": iso(u.last_login)}


def age(birth: dt.date | None) -> int | None:
    if not birth:
        return None
    t = dt.date.today()
    return t.year - birth.year - ((t.month, t.day) < (birth.month, birth.day))


def patient_out(p: Patient, full: bool = True) -> dict:
    d = {"id": p.id, "dni": p.dni, "nombres": p.nombres, "apellidos": p.apellidos,
         "nombre_completo": f"{p.nombres} {p.apellidos}", "fecha_nacimiento": iso(p.fecha_nacimiento),
         "edad": age(p.fecha_nacimiento), "sexo": p.sexo, "telefono": p.telefono}
    if full:
        d.update({"email": p.email, "direccion": p.direccion, "alergias": p.alergias,
                  "antecedentes": p.antecedentes, "created_at": iso(p.created_at)})
    return d


def appointment_out(a: Appointment) -> dict:
    return {"id": a.id, "patient_id": a.patient_id, "doctor_id": a.doctor_id, "fecha_hora": iso(a.fecha_hora),
            "duracion_min": a.duracion_min, "motivo": a.motivo, "estado": a.estado, "notas": a.notas,
            "paciente": f"{a.patient.nombres} {a.patient.apellidos}" if a.patient else None,
            "paciente_dni": a.patient.dni if a.patient else None,
            "medico": a.doctor.nombre if a.doctor else None}


def encounter_out(e: Encounter) -> dict:
    return {"id": e.id, "patient_id": e.patient_id, "doctor_id": e.doctor_id, "appointment_id": e.appointment_id,
            "fecha": iso(e.fecha), "motivo": e.motivo, "examen": e.examen, "diagnostico": e.diagnostico,
            "indicaciones": e.indicaciones, "medico": e.doctor.nombre if e.doctor else None}


def study_out(s: Study, report: Report | None = None) -> dict:
    return {"id": s.id, "patient_id": s.patient_id, "doctor_id": s.doctor_id, "modalidad": s.modalidad,
            "indicacion": s.indicacion, "image_path": s.image_path, "image_width": s.image_width,
            "image_height": s.image_height, "estado": s.estado, "created_at": iso(s.created_at),
            "paciente": f"{s.patient.nombres} {s.patient.apellidos}" if s.patient else None,
            "paciente_dni": s.patient.dni if s.patient else None,
            "medico": s.doctor.nombre if s.doctor else None,
            "report_id": report.id if report else None, "report_estado": report.estado if report else None,
            "urgente": bool(getattr(s, "urgente", False)), "hallazgos_urgentes": getattr(s, "hallazgos_urgentes", None) or [],
            "triaje": getattr(s, "triaje", None)}


def sentence_out(s: ReportSentence) -> dict:
    return {"id": s.id, "orden": s.orden, "sentence_id": s.sentence_key, "seccion": s.seccion,
            "texto_ia": s.texto_ia, "texto_final": s.texto_final, "finding_id": s.finding_id,
            "confianza": s.confianza, "accion": s.accion, "fuentes": s.fuentes or {},
            "revisado_en": iso(s.revisado_en)}


def report_out(r: Report, include_analysis: bool = True) -> dict:
    d = {"id": r.id, "study_id": r.study_id, "doctor_id": r.doctor_id, "estado": r.estado,
         "firmado_en": iso(r.firmado_en), "impresion_final": r.impresion_final, "texto_final": r.texto_final,
         "explicacion_paciente": r.explicacion_paciente, "explicacion_modo": r.explicacion_modo,
         "created_at": iso(r.created_at), "updated_at": iso(r.updated_at),
         "medico": r.doctor.nombre if r.doctor else None,
         "medico_colegiatura": r.doctor.colegiatura if r.doctor else None,
         "sentences": [sentence_out(s) for s in r.sentences],
         "study": study_out(r.study) if r.study else None,
         "disclaimer": "Informe preliminar generado por IA. Requiere validación y firma del médico."}
    if include_analysis and r.analysis:
        a = r.analysis
        d["analysis"] = {"id": a.id, "analysis_uid": a.analysis_uid, "model_version": a.model_version,
                         "config_version": a.config_version, "device": a.device, "findings": a.findings,
                         "heatmaps": a.heatmaps, "boxes": a.boxes, "similar_cases": a.similar_cases,
                         "knowledge": a.knowledge, "generation_mode": a.generation_mode, "llm": a.llm_info,
                         "inference_mode": a.inference_mode,
                         "timings_ms": a.timings_ms, "created_at": iso(a.created_at)}
    return d
