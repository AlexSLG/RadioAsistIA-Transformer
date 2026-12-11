"""Pruebas de las funcionalidades del Sprint 3: PDF, urgencias, estudio previo, notificaciones, límite de login.

Se ejecutan después de test_api.py (que deja firmado el informe de Beto).
"""
import datetime as dt

from app.db import SessionLocal
from app.models import Study, User
from app.services import apply_triage
from tests.conftest import PWD, login


def test_notificacion_al_paciente_al_firmar(client, data):
    hb = login(client, "beto@test.pe")
    r = client.get("/api/notifications", headers=hb).json()
    assert r["unread"] >= 1
    n = next(x for x in r["items"] if x["tipo"] == "informe_firmado")
    assert n["enlace"] == "/paciente"
    assert client.post(f"/api/notifications/{n['id']}/read", headers=hb).json()["leida"] is True
    # Ana no ve ni puede marcar las notificaciones de Beto
    ha = login(client, "ana@test.pe")
    assert all(x["id"] != n["id"] for x in client.get("/api/notifications", headers=ha).json()["items"])
    assert client.post(f"/api/notifications/{n['id']}/read", headers=ha).status_code == 404


def test_pdf_del_informe_firmado(client, data):
    rid = data["report"]
    hm = login(client, "medico@test.pe")
    r = client.get(f"/api/reports/{rid}/pdf", headers=hm)
    assert r.status_code == 200 and r.content[:4] == b"%PDF"
    assert r.headers["content-type"] == "application/pdf"
    assert "RA-" in r.headers["content-disposition"]
    # El paciente descarga su propio PDF; otro paciente no; la asistente no usa el endpoint del médico.
    assert client.get(f"/api/portal/reports/{rid}/pdf", headers=login(client, "beto@test.pe")).content[:4] == b"%PDF"
    assert client.get(f"/api/portal/reports/{rid}/pdf", headers=login(client, "ana@test.pe")).status_code == 404
    assert client.get(f"/api/reports/{rid}/pdf", headers=login(client, "asistente@test.pe")).status_code == 403


def test_apply_triage_solo_presente_y_urgente():
    s = Study(patient_id=1, doctor_id=1, image_path="x")
    apply_triage(s, [{"finding_id": "edema", "name": "Edema", "status": "dudoso", "urgent": True, "probability": 0.4},
                     {"finding_id": "cardiomegalia", "name": "Cardiomegalia", "status": "presente", "urgent": False,
                      "probability": 0.8}], "triaje")
    assert s.urgente is False
    apply_triage(s, [{"finding_id": "neumotorax", "name": "Neumotórax", "status": "presente", "urgent": True,
                      "probability": 0.7}], "triaje")
    assert s.urgente is True and s.hallazgos_urgentes == ["Neumotórax"]


def test_estudio_urgente_primero_y_comparacion_con_previo(client, data):
    db = SessionLocal()
    med = db.query(User).filter_by(email="medico@test.pe").one()
    later = dt.datetime.now(dt.timezone.utc) + dt.timedelta(minutes=5)
    normal = Study(patient_id=data["patient_a"], doctor_id=med.id, image_path="studies/n.png", estado="pendiente",
                   created_at=later - dt.timedelta(minutes=1))
    urgent = Study(patient_id=data["patient_b"], doctor_id=med.id, image_path="studies/u.png", estado="pendiente",
                   created_at=later)
    apply_triage(urgent, [
        {"finding_id": "cardiomegalia", "name": "Cardiomegalia", "status": "presente", "urgent": False, "probability": 0.7},
        {"finding_id": "edema", "name": "Edema pulmonar", "status": "presente", "urgent": True, "probability": 0.6}], "triaje")
    db.add_all([normal, urgent])
    db.commit()
    uid, nid = urgent.id, normal.id
    db.close()
    hm = login(client, "medico@test.pe")
    dash = client.get("/api/dashboard/medico", headers=hm).json()
    ids = [s["id"] for s in dash["estudios_pendientes"]]
    assert ids.index(uid) < ids.index(nid)  # urgente primero aunque sea más reciente
    assert dash["resumen"]["urgentes"] >= 1
    assert next(s for s in dash["estudios_pendientes"] if s["id"] == uid)["hallazgos_urgentes"] == ["Edema pulmonar"]
    # Comparación: el previo firmado de Beto tenía cardiomegalia (editada) -> persiste; el edema es nuevo
    cmp = client.get(f"/api/studies/{uid}/prior", headers=hm).json()
    assert cmp["prior"]["report_id"] == data["report"]
    evo = {r["finding_id"]: r["evolucion"] for r in cmp["comparison"]}
    assert evo == {"cardiomegalia": "persiste", "edema": "nuevo"}
    # Ana no tiene estudios firmados previos
    assert client.get(f"/api/studies/{nid}/prior", headers=hm).json()["prior"] is None
    # Otro médico no accede a la comparación de un estudio ajeno
    assert client.get(f"/api/studies/{uid}/prior", headers=login(client, "medico2@test.pe")).status_code == 403


def test_cita_atendida_notifica_al_asistente(client, data):
    ha = login(client, "asistente@test.pe")
    hm = login(client, "medico@test.pe")
    med_id = client.get("/api/auth/me", headers=hm).json()["id"]
    when = (dt.datetime.now() + dt.timedelta(days=1)).replace(hour=10, minute=0, second=0, microsecond=0)
    a = client.post("/api/appointments", headers=ha, json={"patient_id": data["patient_a"], "doctor_id": med_id,
                                                          "fecha_hora": when.isoformat(), "motivo": "Control"}).json()
    before = client.get("/api/notifications", headers=ha).json()["unread"]
    assert client.patch(f"/api/appointments/{a['id']}", headers=hm, json={"estado": "atendida"}).status_code == 200
    after = client.get("/api/notifications", headers=ha).json()
    assert after["unread"] == before + 1 and after["items"][0]["tipo"] == "cita_atendida"


def test_modo_de_inferencia_solo_admin_y_validado(client, data):
    assert client.put("/api/admin/model/mode", json={"mode": "ensemble"},
                      headers=login(client, "medico@test.pe")).status_code == 403
    assert client.put("/api/admin/model/mode", json={"mode": "magia"},
                      headers=login(client, "admin@test.pe")).status_code == 422


def test_zz_limite_de_intentos_de_login(client, data):
    h = {"X-Forwarded-For": "10.99.99.99"}
    for _ in range(5):
        assert client.post("/api/auth/login", json={"email": "nadie@test.pe", "password": "x"}, headers=h).status_code == 401
    r = client.post("/api/auth/login", json={"email": "nadie@test.pe", "password": "x"}, headers=h)
    assert r.status_code == 429 and "Retry-After" in r.headers
    # Bloqueado también para la IP aunque cambie el correo; otra IP con un usuario válido entra sin problema.
    assert client.post("/api/auth/login", json={"email": "medico@test.pe", "password": PWD}, headers=h).status_code == 429
    assert client.post("/api/auth/login", json={"email": "medico@test.pe", "password": PWD},
                       headers={"X-Forwarded-For": "10.1.1.1"}).status_code == 200
