"""Pruebas del backend con SQLite temporal (no requieren PostgreSQL, ai-service ni Ollama)."""
import os
import sys
import tempfile

_tmp = tempfile.mkdtemp(prefix="radioasist-test-")
os.environ["DATABASE_URL"] = f"sqlite:///{os.path.join(_tmp, 'test.db')}"
os.environ["IMAGES_DIR"] = os.path.join(_tmp, "images")
os.environ["JWT_SECRET"] = "clave-solo-para-pruebas-0123456789abcdef"
os.environ["AI_SERVICE_URL"] = "http://127.0.0.1:9"  # inalcanzable a propósito
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.db import Base, SessionLocal, engine  # noqa: E402
from app.main import app  # noqa: E402
from app.models import AiAnalysis, Patient, Report, ReportSentence, Study, User  # noqa: E402
from app.security import hash_password  # noqa: E402

PWD = "Prueba#2026"


@pytest.fixture(scope="session")
def client():
    Base.metadata.create_all(engine)
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session")
def data(client):
    """Dos pacientes con usuario de portal, un médico, una asistente, un admin y un informe en borrador."""
    db = SessionLocal()
    pa = Patient(dni="99000001", nombres="Ana", apellidos="Prueba Uno")
    pb = Patient(dni="99000002", nombres="Beto", apellidos="Prueba Dos")
    db.add_all([pa, pb])
    db.flush()
    users = {
        "medico": User(nombre="Dra. Test", email="medico@test.pe", password_hash=hash_password(PWD), rol="medico"),
        "medico2": User(nombre="Dr. Otro", email="medico2@test.pe", password_hash=hash_password(PWD), rol="medico"),
        "asistente": User(nombre="Asis Test", email="asistente@test.pe", password_hash=hash_password(PWD), rol="asistente"),
        "admin": User(nombre="Admin Test", email="admin@test.pe", password_hash=hash_password(PWD), rol="admin"),
        "paciente_a": User(nombre="Ana Prueba", email="ana@test.pe", password_hash=hash_password(PWD), rol="paciente",
                           patient_id=pa.id),
        "paciente_b": User(nombre="Beto Prueba", email="beto@test.pe", password_hash=hash_password(PWD), rol="paciente",
                           patient_id=pb.id),
    }
    db.add_all(users.values())
    db.flush()
    study = Study(patient_id=pb.id, doctor_id=users["medico"].id, image_path="studies/test.png", estado="analizado")
    db.add(study)
    db.flush()
    an = AiAnalysis(study_id=study.id, analysis_uid="test-analysis-1", model_version="test", generation_mode="template",
                    findings=[{"finding_id": "cardiomegalia", "name": "Cardiomegalia", "probability": 0.8, "status": "presente"}],
                    heatmaps={"cardiomegalia": "heatmaps/x/cardiomegalia.png"}, boxes={"cardiomegalia": [0.3, 0.4, 0.7, 0.8]})
    db.add(an)
    db.flush()
    rep = Report(study_id=study.id, analysis_id=an.id, doctor_id=users["medico"].id, estado="borrador")
    rep.sentences = [
        ReportSentence(orden=1, sentence_key="s1", seccion="tecnica", texto_ia="Radiografía de tórax frontal."),
        ReportSentence(orden=2, sentence_key="s2", seccion="hallazgos", texto_ia="Silueta cardíaca aumentada.",
                       finding_id="cardiomegalia", confianza=0.8),
        ReportSentence(orden=3, sentence_key="s3", seccion="impresion", texto_ia="Cardiomegalia."),
    ]
    db.add(rep)
    db.commit()
    ids = {"patient_a": pa.id, "patient_b": pb.id, "report": rep.id, "study": study.id,
           "sentences": [s.id for s in rep.sentences]}
    db.close()
    return ids


def login(client, email: str) -> dict:
    r = client.post("/api/auth/login", json={"email": email, "password": PWD})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}
