"""Modelo de datos clínico de RadioAsist IA (mínimo, preparado para crecer).

Las tablas del RAG (rag_cases, rag_knowledge), model_config y ai_meta pertenecen al ai-service, que las crea
de forma idempotente en la misma base de datos.
"""
from __future__ import annotations

import datetime as dt

from sqlalchemy import JSON, Boolean, Date, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint, false as sa_false, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .db import Base

ROLES = ("medico", "asistente", "paciente", "admin")
APPOINTMENT_STATES = ("programada", "en_espera", "atendida", "cancelada")
STUDY_STATES = ("pendiente", "analizado", "firmado")
REPORT_STATES = ("borrador", "firmado")
SENTENCE_ACTIONS = ("pendiente", "aceptada", "editada", "rechazada")
CANDIDATE_STATES = ("propuesto", "aprobado", "rechazado")


def now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


class Patient(Base):
    __tablename__ = "patients"
    id: Mapped[int] = mapped_column(primary_key=True)
    dni: Mapped[str] = mapped_column(String(12), unique=True, index=True)
    nombres: Mapped[str] = mapped_column(String(120))
    apellidos: Mapped[str] = mapped_column(String(120))
    fecha_nacimiento: Mapped[dt.date | None] = mapped_column(Date)
    sexo: Mapped[str | None] = mapped_column(String(1))  # F | M | X
    telefono: Mapped[str | None] = mapped_column(String(30))
    email: Mapped[str | None] = mapped_column(String(160))
    direccion: Mapped[str | None] = mapped_column(String(250))
    alergias: Mapped[str | None] = mapped_column(Text)
    antecedentes: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=now)
    created_by: Mapped[int | None] = mapped_column(ForeignKey("users.id", use_alter=True, name="fk_patients_created_by"))


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)
    nombre: Mapped[str] = mapped_column(String(160))
    email: Mapped[str] = mapped_column(String(160), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(100))
    rol: Mapped[str] = mapped_column(String(20), index=True)
    activo: Mapped[bool] = mapped_column(Boolean, default=True)
    patient_id: Mapped[int | None] = mapped_column(ForeignKey("patients.id"), nullable=True)
    especialidad: Mapped[str | None] = mapped_column(String(120))
    colegiatura: Mapped[str | None] = mapped_column(String(30))
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=now)
    last_login: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))
    patient: Mapped[Patient | None] = relationship(foreign_keys=[patient_id])


class Appointment(Base):
    __tablename__ = "appointments"
    id: Mapped[int] = mapped_column(primary_key=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patients.id"), index=True)
    doctor_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    fecha_hora: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), index=True)
    duracion_min: Mapped[int] = mapped_column(Integer, default=20)
    motivo: Mapped[str] = mapped_column(String(250))
    estado: Mapped[str] = mapped_column(String(20), default="programada")
    notas: Mapped[str | None] = mapped_column(Text)
    creado_por: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=now)
    patient: Mapped[Patient] = relationship(foreign_keys=[patient_id])
    doctor: Mapped[User] = relationship(foreign_keys=[doctor_id])


class Encounter(Base):
    __tablename__ = "encounters"
    id: Mapped[int] = mapped_column(primary_key=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patients.id"), index=True)
    doctor_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    appointment_id: Mapped[int | None] = mapped_column(ForeignKey("appointments.id"))
    fecha: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=now)
    motivo: Mapped[str] = mapped_column(String(250))
    examen: Mapped[str | None] = mapped_column(Text)
    diagnostico: Mapped[str | None] = mapped_column(Text)
    indicaciones: Mapped[str | None] = mapped_column(Text)
    doctor: Mapped[User] = relationship(foreign_keys=[doctor_id])


class Study(Base):
    __tablename__ = "studies"
    id: Mapped[int] = mapped_column(primary_key=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patients.id"), index=True)
    doctor_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    modalidad: Mapped[str] = mapped_column(String(60), default="Radiografía de tórax frontal")
    indicacion: Mapped[str | None] = mapped_column(Text)
    image_path: Mapped[str] = mapped_column(String(300))
    image_width: Mapped[int | None] = mapped_column(Integer)
    image_height: Mapped[int | None] = mapped_column(Integer)
    estado: Mapped[str] = mapped_column(String(20), default="pendiente", index=True)
    subido_por: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    # Triaje: URGENTE si algún hallazgo configurado como urgente queda "presente" (al subir o al analizar).
    urgente: Mapped[bool] = mapped_column(Boolean, default=False, server_default=sa_false(), index=True)
    hallazgos_urgentes: Mapped[list] = mapped_column(JSON, default=list)
    triaje: Mapped[dict | None] = mapped_column(JSON)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=now)
    patient: Mapped[Patient] = relationship(foreign_keys=[patient_id])
    doctor: Mapped[User] = relationship(foreign_keys=[doctor_id])


class AiAnalysis(Base):
    __tablename__ = "ai_analyses"
    id: Mapped[int] = mapped_column(primary_key=True)
    study_id: Mapped[int] = mapped_column(ForeignKey("studies.id"), index=True)
    analysis_uid: Mapped[str] = mapped_column(String(40), unique=True)
    model_version: Mapped[str] = mapped_column(String(60))
    config_version: Mapped[int | None] = mapped_column(Integer)
    device: Mapped[str | None] = mapped_column(String(20))
    findings: Mapped[list] = mapped_column(JSON, default=list)
    heatmaps: Mapped[dict] = mapped_column(JSON, default=dict)
    boxes: Mapped[dict] = mapped_column(JSON, default=dict)
    similar_cases: Mapped[list] = mapped_column(JSON, default=list)
    knowledge: Mapped[list] = mapped_column(JSON, default=list)
    generation_mode: Mapped[str] = mapped_column(String(20))
    inference_mode: Mapped[str | None] = mapped_column(String(20))
    llm_info: Mapped[dict] = mapped_column(JSON, default=dict)
    timings_ms: Mapped[dict] = mapped_column(JSON, default=dict)
    created_by: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=now)


class Report(Base):
    __tablename__ = "reports"
    id: Mapped[int] = mapped_column(primary_key=True)
    study_id: Mapped[int] = mapped_column(ForeignKey("studies.id"), index=True)
    analysis_id: Mapped[int | None] = mapped_column(ForeignKey("ai_analyses.id"))
    doctor_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    estado: Mapped[str] = mapped_column(String(20), default="borrador", index=True)
    firmado_en: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))
    impresion_final: Mapped[str | None] = mapped_column(Text)
    texto_final: Mapped[str | None] = mapped_column(Text)
    explicacion_paciente: Mapped[str | None] = mapped_column(Text)
    explicacion_modo: Mapped[str | None] = mapped_column(String(20))
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=now)
    updated_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=now, onupdate=now)
    sentences: Mapped[list["ReportSentence"]] = relationship(order_by="ReportSentence.orden",
                                                             cascade="all, delete-orphan")
    study: Mapped[Study] = relationship(foreign_keys=[study_id])
    analysis: Mapped[AiAnalysis | None] = relationship(foreign_keys=[analysis_id])
    doctor: Mapped[User] = relationship(foreign_keys=[doctor_id])


class ReportSentence(Base):
    __tablename__ = "report_sentences"
    id: Mapped[int] = mapped_column(primary_key=True)
    report_id: Mapped[int] = mapped_column(ForeignKey("reports.id", ondelete="CASCADE"), index=True)
    orden: Mapped[int] = mapped_column(Integer)
    sentence_key: Mapped[str] = mapped_column(String(10))
    seccion: Mapped[str] = mapped_column(String(20))  # tecnica | hallazgos | impresion
    texto_ia: Mapped[str] = mapped_column(Text)
    texto_final: Mapped[str | None] = mapped_column(Text)
    finding_id: Mapped[str | None] = mapped_column(String(40))
    confianza: Mapped[float | None] = mapped_column(Float)
    accion: Mapped[str] = mapped_column(String(20), default="pendiente")
    fuentes: Mapped[dict] = mapped_column(JSON, default=dict)
    revisado_en: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))


class CaseCandidate(Base):
    __tablename__ = "case_candidates"
    __table_args__ = (UniqueConstraint("report_id"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    report_id: Mapped[int] = mapped_column(ForeignKey("reports.id"))
    estado: Mapped[str] = mapped_column(String(20), default="propuesto")
    propuesto_por: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    revisado_por: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    revisado_en: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))
    comentario: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=now)
    report: Mapped[Report] = relationship(foreign_keys=[report_id])


class AuditLog(Base):
    __tablename__ = "audit_log"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    user_email: Mapped[str | None] = mapped_column(String(160))
    rol: Mapped[str | None] = mapped_column(String(20))
    accion: Mapped[str] = mapped_column(String(60), index=True)
    entidad: Mapped[str | None] = mapped_column(String(40))
    entidad_id: Mapped[str | None] = mapped_column(String(40))
    detalle: Mapped[dict | None] = mapped_column(JSON)
    ip: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=now, server_default=func.now(), index=True)


class Notification(Base):
    """Notificación interna (campana): informe firmado para el paciente, cita atendida para el asistente, etc."""
    __tablename__ = "notifications"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    tipo: Mapped[str] = mapped_column(String(40))
    titulo: Mapped[str] = mapped_column(String(160))
    mensaje: Mapped[str | None] = mapped_column(Text)
    enlace: Mapped[str | None] = mapped_column(String(200))
    leida: Mapped[bool] = mapped_column(Boolean, default=False, server_default=sa_false(), index=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=now)
