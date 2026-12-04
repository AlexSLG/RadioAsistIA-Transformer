"""Login, control de acceso por rol (RBAC), aislamiento entre pacientes y firma del informe."""
from tests.conftest import PWD, login


def test_health(client):
    assert client.get("/api/health").json()["status"] == "ok"


def test_login_ok_y_me(client, data):
    h = login(client, "medico@test.pe")
    me = client.get("/api/auth/me", headers=h).json()
    assert me["rol"] == "medico" and me["email"] == "medico@test.pe"


def test_login_incorrecto(client, data):
    r = client.post("/api/auth/login", json={"email": "medico@test.pe", "password": "otra-clave"})
    assert r.status_code == 401


def test_sin_token_es_401(client, data):
    assert client.get("/api/patients").status_code == 401


def test_token_alterado_es_401(client, data):
    h = login(client, "medico@test.pe")
    h["Authorization"] = h["Authorization"][:-3] + "abc"
    assert client.get("/api/auth/me", headers=h).status_code == 401


def test_rbac_paciente_no_accede_a_vistas_clinicas(client, data):
    h = login(client, "ana@test.pe")
    assert client.get("/api/patients", headers=h).status_code == 403
    assert client.get(f"/api/reports/{data['report']}", headers=h).status_code == 403
    assert client.get("/api/users", headers=h).status_code == 403
    assert client.get("/api/admin/audit", headers=h).status_code == 403


def test_rbac_asistente_no_firma_ni_administra(client, data):
    h = login(client, "asistente@test.pe")
    assert client.post(f"/api/reports/{data['report']}/sign", json={}, headers=h).status_code == 403
    assert client.get("/api/users", headers=h).status_code == 403
    assert client.get("/api/patients", headers=h).status_code == 200  # la asistente sí gestiona pacientes


def test_admin_no_ve_informes_clinicos(client, data):
    h = login(client, "admin@test.pe")
    assert client.get(f"/api/reports/{data['report']}", headers=h).status_code == 403
    assert client.get("/api/users", headers=h).status_code == 200


def test_otro_medico_no_modifica_el_informe(client, data):
    h = login(client, "medico2@test.pe")
    sid = data["sentences"][1]
    r = client.patch(f"/api/reports/{data['report']}/sentences/{sid}", json={"accion": "aceptada"}, headers=h)
    assert r.status_code == 403


def test_paciente_no_ve_borrador_ni_informe_ajeno(client, data):
    # Beto (dueño del estudio) no ve el informe mientras está en borrador
    hb = login(client, "beto@test.pe")
    assert client.get("/api/portal/reports", headers=hb).json() == []
    assert client.get(f"/api/portal/reports/{data['report']}", headers=hb).status_code == 404


def test_firma_requiere_revisar_todas_las_oraciones(client, data):
    h = login(client, "medico@test.pe")
    rid = data["report"]
    s1, s2, s3 = data["sentences"]
    assert client.patch(f"/api/reports/{rid}/sentences/{s1}", json={"accion": "aceptada"}, headers=h).status_code == 200
    r = client.post(f"/api/reports/{rid}/sign", json={}, headers=h)
    assert r.status_code == 422  # faltan oraciones por revisar
    r = client.patch(f"/api/reports/{rid}/sentences/{s2}", json={"accion": "editada", "texto_final": "Cardiomegalia leve."},
                     headers=h)
    assert r.status_code == 200 and r.json()["texto_final"] == "Cardiomegalia leve."
    assert client.patch(f"/api/reports/{rid}/sentences/{s3}", json={"accion": "aceptada"}, headers=h).status_code == 200
    r = client.post(f"/api/reports/{rid}/sign", json={"proponer_caso": True}, headers=h)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["estado"] == "firmado"
    assert "Cardiomegalia leve." in body["texto_final"]
    # Firmado: ya no se puede modificar
    assert client.patch(f"/api/reports/{rid}/sentences/{s3}", json={"accion": "rechazada"}, headers=h).status_code == 409


def test_paciente_ve_solo_su_informe_firmado(client, data):
    rid = data["report"]
    hb = login(client, "beto@test.pe")
    lst = client.get("/api/portal/reports", headers=hb).json()
    assert [r["id"] for r in lst] == [rid]
    view = lst[0]
    assert "cardiomegalia" in view["heatmaps"]  # oración aceptada/editada -> su mapa es visible
    assert all("texto_ia" not in o for o in view["oraciones"])  # nunca se expone el texto de la IA sin revisar
    # Ana (otra paciente) no puede leer el informe de Beto aunque conozca su id
    ha = login(client, "ana@test.pe")
    assert client.get(f"/api/portal/reports/{rid}", headers=ha).status_code == 404
    assert client.get("/api/portal/reports", headers=ha).json() == []


def test_archivos_protegidos_por_rol(client, data):
    ha = login(client, "ana@test.pe")
    assert client.get("/api/files/studies/test.png", headers=ha).status_code in (403, 404)
    assert client.get("/api/files/../etc/passwd", headers=login(client, "medico@test.pe")).status_code in (400, 403, 404)


def test_auditoria_registra_firma(client, data):
    h = login(client, "admin@test.pe")
    r = client.get("/api/admin/audit", headers=h)
    assert r.status_code == 200
    payload = r.json()
    items = payload["items"] if isinstance(payload, dict) else payload
    assert any(i["accion"] == "informe_firmado" for i in items)


def test_password_no_se_expone(client, data):
    h = login(client, "admin@test.pe")
    users = client.get("/api/users", headers=h).json()
    assert users and all("password_hash" not in u for u in users)
    assert PWD not in str(users)
