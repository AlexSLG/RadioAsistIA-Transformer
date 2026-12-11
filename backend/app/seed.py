"""Datos de demostración (claramente ficticios).

  python -m app.seed            # crea usuarios, pacientes, citas, estudios (idempotente)
  python -m app.seed --reset    # borra datos clínicos y vuelve a crearlos
  python -m app.seed --no-ai    # no genera el informe firmado de ejemplo (no llama al ai-service)
"""
from __future__ import annotations

import argparse
import secrets
import datetime as dt
import logging
import os
import sys
import time

from sqlalchemy import delete, select, text

from .config import get_settings
from .db import SessionLocal
from .models import (AiAnalysis, Appointment, AuditLog, CaseCandidate, Encounter, Notification, Patient, Report,
                     ReportSentence, Study, User)
from .routers.clinical import TZ
from .routers.studies import build_final_text, persist_analysis
from .security import hash_password
from .services import AIClient, get_storage, new_study_path, sanitize_image, triage_study

logging.basicConfig(level=logging.INFO, format="%(levelname)s seed: %(message)s")
log = logging.getLogger("seed")

PATIENTS = [
    # dni, nombres, apellidos, nacimiento, sexo, teléfono, alergias, antecedentes
    ("90000001", "Rosa", "Ejemplo Huamán", dt.date(1968, 4, 12), "F", "900 000 001", "Penicilina",
     "Hipertensión arterial en tratamiento. Exfumadora (10 paquetes-año)."),
    ("90000002", "Carlos", "Prueba Mendoza", dt.date(1955, 9, 3), "M", "900 000 002", "Ninguna conocida",
     "Insuficiencia cardíaca con fracción de eyección reducida. Diabetes mellitus tipo 2."),
    ("90000003", "Lucía", "Demo Vargas", dt.date(1990, 1, 25), "F", "900 000 003", "Ninguna conocida",
     "Asma leve intermitente."),
    ("90000004", "Jorge", "Ficticio Quispe", dt.date(1979, 11, 8), "M", "900 000 004", "AINE (urticaria)",
     "Tabaquismo activo. Tos crónica."),
    ("90000005", "Elena", "Simulada Rojas", dt.date(1947, 6, 30), "F", "900 000 005", "Sulfas",
     "EPOC. Fibrilación auricular anticoagulada."),
    ("90000006", "Miguel", "Ensayo Paredes", dt.date(2001, 2, 14), "M", "900 000 006", "Ninguna conocida",
     "Sin antecedentes de importancia. Deportista."),
    ("90000007", "Ana", "Muestra Castillo", dt.date(1983, 8, 19), "F", "900 000 007", "Látex",
     "Hipotiroidismo. Cirugía de vesícula (2019)."),
    ("90000008", "Luis", "Modelo Chávez", dt.date(1962, 12, 2), "M", "900 000 008", "Ninguna conocida",
     "Tuberculosis pulmonar tratada (2005). Dislipidemia."),
]


def _pw(env_value: str, who: str) -> str:
    """Contraseña demo desde .env; si falta, se genera una aleatoria y se muestra una sola vez en el log."""
    if env_value:
        return env_value
    pw = secrets.token_urlsafe(12)
    log.warning("DEMO_*_PASSWORD de %s no definida en .env: contraseña generada -> %s", who, pw)
    return pw


def reset(db) -> None:
    for model in (Notification, CaseCandidate, ReportSentence, Report, AiAnalysis, Study, Encounter, Appointment, AuditLog):
        db.execute(delete(model))
    db.execute(User.__table__.update().values(patient_id=None))
    db.execute(Patient.__table__.update().values(created_by=None))
    db.execute(delete(User))
    db.execute(delete(Patient))
    # Los casos validados del índice RAG provienen de informes que se acaban de borrar.
    if db.execute(text("SELECT to_regclass('public.rag_cases')")).scalar():
        n = db.execute(text("DELETE FROM rag_cases WHERE origin = 'validado'")).rowcount
        log.info("Casos validados retirados del índice RAG: %d", n)
    db.commit()
    log.info("Datos clínicos borrados.")


def seed_users(db, s) -> dict[str, User]:
    specs = [
        ("medico@demo.pe", "Dra. Valeria Demo Salazar", "medico", _pw(s.demo_medico_password, "medico@demo.pe"),
         {"especialidad": "Medicina interna", "colegiatura": "CMP 000001 (ficticio)"}),
        ("asistente@demo.pe", "Martín Ejemplo Torres", "asistente", _pw(s.demo_asistente_password, "asistente@demo.pe"), {}),
        ("paciente@demo.pe", "Rosa Ejemplo Huamán", "paciente", _pw(s.demo_paciente_password, "paciente@demo.pe"), {}),
        ("admin@demo.pe", "Administrador del sistema", "admin", _pw(s.demo_admin_password, "admin@demo.pe"), {}),
    ]
    users = {}
    for email, nombre, rol, pw, extra in specs:
        u = db.scalar(select(User).where(User.email == email))
        if not u:
            u = User(email=email, nombre=nombre, rol=rol, password_hash=hash_password(pw), activo=True, **extra)
            db.add(u)
            log.info("Usuario creado: %s (%s)", email, rol)
        users[rol] = u
    db.flush()
    return users


def seed_patients(db, users) -> list[Patient]:
    out = []
    for dni, nom, ape, nac, sexo, tel, alerg, ant in PATIENTS:
        p = db.scalar(select(Patient).where(Patient.dni == dni))
        if not p:
            p = Patient(dni=dni, nombres=nom, apellidos=ape, fecha_nacimiento=nac, sexo=sexo, telefono=tel,
                        email=f"{nom.lower()}.{dni[-2:]}@ejemplo.pe", alergias=alerg, antecedentes=ant,
                        direccion="Dirección ficticia, Lima", created_by=users["asistente"].id)
            db.add(p)
        out.append(p)
    db.flush()
    users["paciente"].patient_id = out[0].id
    return out


def seed_appointments(db, users, patients) -> None:
    if db.scalar(select(Appointment).limit(1)):
        return
    doc, asis = users["medico"], users["asistente"]
    today = dt.datetime.now(TZ).date()

    def at(day_offset, h, m=0):
        return dt.datetime.combine(today + dt.timedelta(days=day_offset), dt.time(h, m), tzinfo=TZ)

    plan = [
        (0, 8, 30, 1, "Disnea de esfuerzo progresiva, control de insuficiencia cardíaca", "atendida"),
        (0, 9, 0, 2, "Tos y fiebre de 4 días", "en_espera"),
        (0, 9, 30, 0, "Control de hipertensión y lectura de radiografía", "programada"),
        (0, 10, 30, 3, "Tos crónica, evaluación por tabaquismo", "programada"),
        (0, 11, 30, 4, "Control de EPOC", "programada"),
        (0, 12, 0, 6, "Chequeo preventivo", "cancelada"),
        (1, 9, 0, 5, "Dolor torácico al hacer deporte", "programada"),
        (1, 10, 0, 7, "Control post tuberculosis", "programada"),
        (2, 8, 30, 0, "Resultados de laboratorio", "programada"),
        (3, 11, 0, 2, "Control post tratamiento", "programada"),
        (-7, 10, 0, 0, "Control anual", "atendida"),
        (-1, 8, 30, 4, "Control de EPOC, espirometría", "atendida"),
        (-1, 15, 0, 6, "Chequeo preventivo (reprogramado)", "atendida"),
        (-2, 10, 0, 3, "Tos crónica", "cancelada"),
        (1, 15, 30, 1, "Control de diuréticos", "programada"),
        (2, 16, 0, 5, "Evaluación preoperatoria", "programada"),
        (4, 9, 0, 2, "Control de neumonía", "programada"),
        (4, 11, 30, 7, "Lectura de radiografía de control", "programada"),
    ]
    for d, h, m, pi, motivo, estado in plan:
        db.add(Appointment(patient_id=patients[pi].id, doctor_id=doc.id, fecha_hora=at(d, h, m), motivo=motivo,
                           estado=estado, creado_por=asis.id))
    db.flush()


def _demo_image(name: str) -> bytes | None:
    path = os.path.join(get_settings().demo_dir, name)
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return f.read()


def seed_studies(db, users, patients) -> None:
    if db.scalar(select(Study).limit(1)):
        return
    doc, asis = users["medico"], users["asistente"]
    for pi, img, indicacion in [(1, "demo_01.jpg", "Disnea de esfuerzo; descartar cardiomegalia o derrame."),
                                (2, "demo_03.jpg", "Fiebre y tos productiva; descartar neumonía.")]:
        data = _demo_image(img)
        if data is None:
            log.warning("No se encontró demo_images/%s: ejecute primero 'make index'. Se omite el estudio.", img)
            continue
        clean, w, h = sanitize_image(data, "image/jpeg")
        rel = get_storage().save(new_study_path(), clean)
        db.add(Study(patient_id=patients[pi].id, doctor_id=doc.id, indicacion=indicacion, image_path=rel,
                     image_width=w, image_height=h, estado="pendiente", subido_por=asis.id))
    db.flush()


def seed_signed_example(db, users, patients) -> None:
    """Informe firmado para el paciente demo (Rosa), para que 'Mi historia' tenga contenido."""
    doc, pac = users["medico"], patients[0]
    if db.scalar(select(Study).where(Study.patient_id == pac.id)):
        return
    data = _demo_image("demo_08.jpg") or _demo_image("demo_02.jpg")
    if data is None:
        log.warning("Sin imágenes demo: se omite el informe firmado de ejemplo.")
        return
    ai = AIClient(get_settings().ai_service_url)
    for _ in range(60):
        if ai.health().get("models_loaded"):
            break
        log.info("Esperando a que el ai-service termine de cargar...")
        time.sleep(5)
    else:
        log.warning("ai-service no disponible: se omite el informe firmado de ejemplo.")
        return
    clean, w, h = sanitize_image(data, "image/jpeg")
    rel = get_storage().save(new_study_path(), clean)
    st = Study(patient_id=pac.id, doctor_id=doc.id, indicacion="Control anual; antecedente de tabaquismo.",
               image_path=rel, image_width=w, image_height=h, estado="pendiente", subido_por=doc.id,
               created_at=dt.datetime.now(TZ) - dt.timedelta(days=7))
    db.add(st)
    db.flush()
    log.info("Generando informe de ejemplo con el ai-service (puede tardar ~1 min en CPU)...")
    result = ai.analyze_sync(clean)
    r = persist_analysis(db, st, result, doc.id)
    for s in r.sentences:
        s.accion, s.texto_final, s.revisado_en = "aceptada", s.texto_ia, dt.datetime.now(TZ)
    r.texto_final, r.impresion_final = build_final_text(r)
    r.estado, r.firmado_en = "firmado", dt.datetime.now(TZ) - dt.timedelta(days=7)
    st.estado = "firmado"
    db.add(Encounter(patient_id=pac.id, doctor_id=doc.id, fecha=dt.datetime.now(TZ) - dt.timedelta(days=7),
                     motivo="Control anual", examen="PA 128/82 mmHg, FC 74 lpm, SatO2 97 %. Murmullo vesicular conservado.",
                     diagnostico="Hipertensión arterial controlada.",
                     indicaciones="Continuar losartán 50 mg cada 24 horas. Dieta baja en sal y caminata de 30 minutos "
                                  "diarios. Control en 3 meses con análisis de laboratorio."))
    db.commit()
    log.info("Informe firmado de ejemplo creado (modo %s).", result["generation_mode"])


FOLLOWUP_IMAGE = os.environ.get("SEED_FOLLOWUP_IMAGE", "demo_11.jpg")


def seed_followup_study(db, users, patients) -> None:
    """Estudio NUEVO pendiente para Rosa (que ya tiene uno firmado): permite la comparación con el previo."""
    doc, pac = users["medico"], patients[0]
    if db.scalar(select(Study).where(Study.patient_id == pac.id, Study.estado != "firmado")):
        return
    if not db.scalar(select(Study).where(Study.patient_id == pac.id, Study.estado == "firmado")):
        return
    data = _demo_image(FOLLOWUP_IMAGE) or _demo_image("demo_05.jpg")
    if data is None:
        return
    clean, w, h = sanitize_image(data, "image/jpeg")
    rel = get_storage().save(new_study_path(), clean)
    db.add(Study(patient_id=pac.id, doctor_id=doc.id, indicacion="Disnea y edemas en miembros inferiores desde hace 1 semana.",
                 image_path=rel, image_width=w, image_height=h, estado="pendiente", subido_por=users["asistente"].id))
    db.commit()
    log.info("Estudio de control pendiente creado para la paciente demo (comparación con estudio previo).")


def triage_pending(db) -> None:
    """Triaje (urgencia) de los estudios pendientes que aún no lo tienen."""
    n = 0
    for st in db.scalars(select(Study).where(Study.estado == "pendiente", Study.triaje.is_(None))):
        if triage_study(st, get_storage().read(st.image_path)):
            n += 1
    db.commit()
    urg = db.scalars(select(Study).where(Study.urgente.is_(True), Study.estado != "firmado")).all()
    log.info("Triaje aplicado a %d estudio(s); urgentes: %s", n, [s.id for s in urg])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--no-ai", action="store_true")
    args = ap.parse_args(argv)
    s = get_settings()
    db = SessionLocal()
    try:
        if args.reset:
            reset(db)
        users = seed_users(db, s)
        patients = seed_patients(db, users)
        seed_appointments(db, users, patients)
        seed_studies(db, users, patients)
        db.commit()
        if not args.no_ai:
            try:
                seed_signed_example(db, users, patients)
            except Exception as e:  # noqa: BLE001
                db.rollback()
                log.warning("No se pudo crear el informe firmado de ejemplo: %s", e)
            try:
                seed_followup_study(db, users, patients)
                triage_pending(db)
            except Exception as e:  # noqa: BLE001
                db.rollback()
                log.warning("No se pudo completar el triaje del seed: %s", e)
        log.info("Seed completo. Usuarios: medico@demo.pe, asistente@demo.pe, paciente@demo.pe, admin@demo.pe")
    finally:
        db.close()


if __name__ == "__main__":
    sys.exit(main())
