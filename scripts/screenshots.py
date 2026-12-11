"""Capturas de pantalla reproducibles de RadioAsist IA (make screenshots).

Corre en el contenedor oficial de Playwright (Chromium sin interfaz) contra el frontend del compose y guarda
PNG de 1920x1080 en reports/screenshots/. Usa solo los usuarios y datos ficticios del seed.

  BASE_URL=http://frontend:80 python scripts/screenshots.py
"""
from __future__ import annotations

import os
import sys
import time

from playwright.sync_api import Page, sync_playwright

BASE = os.environ.get("BASE_URL", "http://localhost:8088").rstrip("/")
OUT = os.environ.get("SCREENSHOTS_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                     "reports", "screenshots"))
USERS = {
    "medico": ("medico@demo.pe", os.environ.get("DEMO_MEDICO_PASSWORD") or "Medico#2026"),
    "asistente": ("asistente@demo.pe", os.environ.get("DEMO_ASISTENTE_PASSWORD") or "Asistente#2026"),
    "paciente": ("paciente@demo.pe", os.environ.get("DEMO_PACIENTE_PASSWORD") or "Paciente#2026"),
    "admin": ("admin@demo.pe", os.environ.get("DEMO_ADMIN_PASSWORD") or "Admin#2026"),
}
VIEW = {"width": 1920, "height": 1080}
done: list[str] = []


def shot(page: Page, name: str, full: bool = False) -> None:
    page.wait_for_timeout(700)  # animaciones de entrada
    path = os.path.join(OUT, f"{name}.png")
    page.screenshot(path=path, full_page=full)
    done.append(path)
    print(f"  ✓ {name}.png", flush=True)


def login(page: Page, role: str) -> str:
    email, pwd = USERS[role]
    page.goto(f"{BASE}/login")
    page.fill('input[type="email"]', email)
    page.fill('input[autocomplete="current-password"]', pwd)
    page.click('button[type="submit"]')
    page.wait_for_url(lambda u: "/login" not in u, timeout=20000)
    page.wait_for_load_state("networkidle")
    return page.evaluate("() => sessionStorage.getItem('radioasist_token')")


def api(page: Page, token: str, path: str):
    r = page.request.get(f"{BASE}/api{path}", headers={"Authorization": f"Bearer {token}"})
    if not r.ok:
        raise RuntimeError(f"GET {path}: {r.status} {r.text()[:200]}")
    return r


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        ctx = lambda: browser.new_context(viewport=VIEW, device_scale_factor=1, locale="es-PE",  # noqa: E731
                                          timezone_id="America/Lima")

        # 1) Login
        c = ctx()
        page = c.new_page()
        page.goto(f"{BASE}/login")
        page.wait_for_load_state("networkidle")
        shot(page, "01_login")

        # 2-6) Médico
        token = login(page, "medico")
        shot(page, "02_medico_dashboard_urgente")
        pend = api(page, token, "/studies").json()
        target = None
        for s in pend:
            if s["estado"] != "firmado" and api(page, token, f"/studies/{s['id']}/prior").json().get("prior"):
                target = s
                break
        target = target or next((s for s in pend if s["estado"] != "firmado"), None)
        if target:
            page.goto(f"{BASE}/medico/analisis/{target['id']}")
            page.wait_for_load_state("networkidle")
            if page.get_by_role("button", name="Analizar con IA").count():
                page.get_by_role("button", name="Analizar con IA").click()
            page.get_by_text("Hallazgos detectados").wait_for(timeout=300000)
            page.wait_for_load_state("networkidle")
            item = page.locator("li", has_text="zona en la imagen").first
            if item.count():
                item.hover()
            page.wait_for_timeout(1200)
            shot(page, "03_analisis_oracion_mapa")
            if page.get_by_role("button", name="Comparar").count():
                page.get_by_role("button", name="Comparar").click()
                page.wait_for_timeout(800)
                row = page.locator("tbody tr").first
                if row.count():
                    row.hover()
                page.wait_for_timeout(1500)
                shot(page, "04_comparacion_estudio_previo")
                page.keyboard.press("Escape")
            if page.get_by_label("Abrir asistente de consulta").count():
                page.get_by_label("Abrir asistente de consulta").click()
                page.get_by_text("¿Qué signos radiográficos apoyan el hallazgo principal?").click()
                try:
                    page.locator("aside summary", has_text="Fuentes").first.wait_for(timeout=150000)
                    page.locator("aside summary", has_text="Fuentes").first.click()
                except Exception as e:  # noqa: BLE001
                    print(f"  (chat sin respuesta a tiempo: {e})")
                page.wait_for_timeout(800)
                shot(page, "05_asistente_chat")
        else:
            print("  (no hay estudios por analizar: se omiten 03-05)")

        # 6) Primera página del PDF de un informe firmado
        signed = api(page, token, "/reports?estado=firmado").json()
        if signed:
            pdf = api(page, token, f"/reports/{signed[0]['id']}/pdf").body()
            with open(os.path.join(OUT, "informe_ejemplo.pdf"), "wb") as fh:
                fh.write(pdf)
            try:
                import fitz  # PyMuPDF
                doc = fitz.open(stream=pdf, filetype="pdf")
                pix = doc[0].get_pixmap(dpi=150)
                path = os.path.join(OUT, "06_pdf_primera_pagina.png")
                pix.save(path)
                done.append(path)
                print("  ✓ 06_pdf_primera_pagina.png")
            except Exception as e:  # noqa: BLE001
                print(f"  (no se pudo renderizar el PDF: {e})")
        c.close()

        # 7) Calendario del asistente
        c = ctx()
        page = c.new_page()
        login(page, "asistente")
        page.goto(f"{BASE}/asistente/agenda?vista=semana")
        page.wait_for_load_state("networkidle")
        shot(page, "07_asistente_calendario_semana")
        page.goto(f"{BASE}/asistente/agenda?vista=dia")
        page.wait_for_load_state("networkidle")
        shot(page, "07b_asistente_calendario_dia")
        c.close()

        # 8) Historia del paciente
        c = ctx()
        page = c.new_page()
        login(page, "paciente")
        page.wait_for_timeout(1500)
        shot(page, "08_paciente_historia")
        c.close()

        # 9-10) Administrador
        c = ctx()
        page = c.new_page()
        login(page, "admin")
        page.goto(f"{BASE}/admin/modelo")
        page.wait_for_load_state("networkidle")
        page.wait_for_timeout(1500)
        shot(page, "09_admin_panel_ia")
        page.goto(f"{BASE}/admin")
        page.wait_for_load_state("networkidle")
        shot(page, "10_admin_usuarios")
        c.close()
        browser.close()
    print(f"{len(done)} capturas en {OUT}")
    return 0 if done else 1


if __name__ == "__main__":
    t0 = time.time()
    rc = main()
    print(f"Tiempo: {time.time() - t0:.0f} s")
    sys.exit(rc)
