"""PDF del informe firmado (para el médico y el paciente) con reportlab.

Incluye: datos del paciente y del médico, fechas, código del informe, la radiografía con los mapas de calor de las
oraciones ACEPTADAS o EDITADAS (nunca de las rechazadas), hallazgos e impresión firmados, firma y el aviso
"Informe preliminar asistido por IA, validado por el médico".
"""
from __future__ import annotations

import datetime as dt
import io
from zoneinfo import ZoneInfo

from PIL import Image, ImageDraw
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (HRFlowable, Image as RLImage, KeepTogether, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)
from xml.sax.saxutils import escape

from .models import Report

TZ = ZoneInfo("America/Lima")
NOTICE = "Informe preliminar asistido por IA, validado por el médico"
BRAND = colors.HexColor("#0f4c81")
MAP_COLORS = [(230, 57, 70), (29, 120, 220), (46, 160, 67), (245, 159, 0), (142, 68, 173), (0, 150, 150), (200, 80, 160)]
SECTIONS = (("tecnica", "Técnica"), ("hallazgos", "Hallazgos"), ("impresion", "Impresión"))


def _cmp(colegiatura: str | None) -> str:
    """Colegiatura con el prefijo CMP una sola vez (en la BD puede venir ya con él)."""
    c = (colegiatura or "—").strip()
    return c if c.upper().startswith("CMP") or c == "—" else f"CMP {c}"


def report_code(r: Report) -> str:
    year = (r.firmado_en or r.created_at or dt.datetime.now(dt.timezone.utc)).astimezone(TZ).year
    return f"RA-{year}-{r.id:06d}"


def _fmt_dt(x: dt.datetime | None) -> str:
    return x.astimezone(TZ).strftime("%d/%m/%Y %H:%M") if x else "—"


def _age(born: dt.date | None, at: dt.date) -> str:
    if not born:
        return "—"
    years = at.year - born.year - ((at.month, at.day) < (born.month, born.day))
    return f"{years} años"


def accepted_findings(r: Report) -> list[tuple[str, str]]:
    """(finding_id, nombre) de las oraciones aceptadas/editadas que tienen mapa de calor."""
    names = {f["finding_id"]: f["name"] for f in (r.analysis.findings if r.analysis else [])}
    heat = (r.analysis.heatmaps or {}) if r.analysis else {}
    out, seen = [], set()
    for s in r.sentences:
        if s.accion in ("aceptada", "editada") and s.finding_id and s.finding_id in heat and s.finding_id not in seen:
            seen.add(s.finding_id)
            out.append((s.finding_id, names.get(s.finding_id, s.finding_id)))
    return out


def compose_image(r: Report, read_file) -> tuple[bytes, list[tuple[str, tuple[int, int, int]]]]:
    """Radiografía en gris con los mapas de calor (aceptados) superpuestos y sus cajas, como PNG."""
    base = Image.open(io.BytesIO(read_file(r.study.image_path))).convert("L").convert("RGBA")
    base.thumbnail((900, 900))
    W, H = base.size
    legend = []
    draw_layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(draw_layer)
    for i, (fid, name) in enumerate(accepted_findings(r)):
        color = MAP_COLORS[i % len(MAP_COLORS)]
        try:
            hm = Image.open(io.BytesIO(read_file(r.analysis.heatmaps[fid]))).convert("RGBA").resize(base.size)
            # El PNG del mapa ya es RGBA (transparente donde no hay activación): se atenúa para no tapar la imagen.
            alpha = hm.getchannel("A").point(lambda v: int(v * 0.55))
            hm.putalpha(alpha)
            base = Image.alpha_composite(base, hm)
        except Exception:  # noqa: BLE001 — un mapa ausente no impide el PDF
            pass
        box = (r.analysis.boxes or {}).get(fid)
        if box:
            x0, y0, x1, y1 = box[0] * W, box[1] * H, box[2] * W, box[3] * H
            d.rectangle([x0, y0, x1, y1], outline=color + (255,), width=3)
            d.rectangle([x0, max(y0 - 18, 0), x0 + 8 + 7 * len(name), max(y0 - 18, 0) + 18], fill=color + (220,))
            d.text((x0 + 4, max(y0 - 16, 2)), name, fill=(255, 255, 255, 255))
        legend.append((name, color))
    out = Image.alpha_composite(base, draw_layer).convert("RGB")
    buf = io.BytesIO()
    out.save(buf, format="PNG", optimize=True)
    return buf.getvalue(), legend


def build_pdf(r: Report, read_file, for_patient: bool = False) -> bytes:
    p = r.study.patient
    doc_user = r.doctor
    code = report_code(r)
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=16 * mm,
                            bottomMargin=18 * mm, title=f"Informe {code}", author=doc_user.nombre if doc_user else "",
                            subject="Informe de radiografía de tórax", creator="RadioAsist IA")
    ss = getSampleStyleSheet()
    st = {
        "h1": ParagraphStyle("h1", parent=ss["Title"], fontSize=16, leading=19, textColor=BRAND, alignment=0, spaceAfter=0),
        "sub": ParagraphStyle("sub", parent=ss["Normal"], fontSize=9, textColor=colors.HexColor("#555555")),
        "h2": ParagraphStyle("h2", parent=ss["Heading2"], fontSize=11.5, leading=14, textColor=BRAND, spaceBefore=8, spaceAfter=3),
        "body": ParagraphStyle("body", parent=ss["Normal"], fontSize=10, leading=14),
        "small": ParagraphStyle("small", parent=ss["Normal"], fontSize=8, leading=10, textColor=colors.HexColor("#555555")),
        "cell": ParagraphStyle("cell", parent=ss["Normal"], fontSize=9, leading=11.5),
        "notice": ParagraphStyle("notice", parent=ss["Normal"], fontSize=9.5, leading=12, alignment=TA_CENTER,
                                 textColor=colors.HexColor("#7a4b00")),
    }
    E = []
    head = Table([[Paragraph("RadioAsist IA · Informe de radiografía de tórax", st["h1"]),
                   Paragraph(f"<b>Código:</b> {code}<br/><b>Firmado:</b> {_fmt_dt(r.firmado_en)}", st["sub"])]],
                 colWidths=[118 * mm, 60 * mm])
    head.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ALIGN", (1, 0), (1, 0), "RIGHT")]))
    E += [head, HRFlowable(width="100%", color=BRAND, thickness=1.2, spaceBefore=4, spaceAfter=6)]

    fecha_estudio = r.study.created_at.astimezone(TZ).date() if r.study.created_at else dt.date.today()
    sexo = {"F": "Femenino", "M": "Masculino", "X": "No especificado"}.get(p.sexo or "", "—")
    C = lambda t: Paragraph(t, st["cell"])  # noqa: E731
    info = [
        [C("<b>Paciente</b>"), C(escape(f"{p.nombres} {p.apellidos}")), C("<b>Médico</b>"), C(escape(doc_user.nombre if doc_user else "—"))],
        [C("<b>DNI</b>"), C(escape(p.dni)), C("<b>Colegiatura</b>"), C(escape(doc_user.colegiatura or "—") if doc_user else "—")],
        [C("<b>Edad / sexo</b>"), C(f"{_age(p.fecha_nacimiento, fecha_estudio)} · {sexo}"), C("<b>Especialidad</b>"),
         C(escape(doc_user.especialidad or "—") if doc_user else "—")],
        [C("<b>Estudio</b>"), C(escape(r.study.modalidad)), C("<b>Fecha del estudio</b>"), C(_fmt_dt(r.study.created_at))],
        [C("<b>Indicación</b>"), C(escape(r.study.indicacion or "—")), C("<b>Fecha de firma</b>"), C(_fmt_dt(r.firmado_en))],
    ]
    t = Table(info, colWidths=[26 * mm, 63 * mm, 30 * mm, 59 * mm])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d0d7de")),
                           ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f2f6fa")),
                           ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#f2f6fa")),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 3),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    E += [t, Spacer(1, 6)]

    # Imagen + texto del informe lado a lado
    img_flow = []
    try:
        png, legend = compose_image(r, read_file)
        im = Image.open(io.BytesIO(png))
        w = 82 * mm
        h = w * im.height / im.width
        if h > 105 * mm:
            h = 105 * mm
            w = h * im.width / im.height
        img_flow.append(RLImage(io.BytesIO(png), width=w, height=h))
        if legend:
            img_flow.append(Spacer(1, 3))
            img_flow.append(Paragraph(" · ".join(
                f'<font color="#{c[0]:02x}{c[1]:02x}{c[2]:02x}"><b>{escape(n)}</b></font>' for n, c in legend), st["small"]))
            img_flow.append(Paragraph("Mapas de calor de los hallazgos aceptados por el médico (zona en la que se "
                                      "basó la IA; no delimitan la lesión).", st["small"]))
    except Exception:  # noqa: BLE001
        img_flow.append(Paragraph("Imagen no disponible.", st["small"]))

    txt = []
    for sec, title in SECTIONS:
        items = [s for s in r.sentences if s.seccion == sec and s.accion in ("aceptada", "editada") and s.texto_final]
        if not items:
            continue
        txt.append(Paragraph(title, st["h2"]))
        for s in items:
            txt.append(Paragraph(escape(s.texto_final), st["body"]))
            txt.append(Spacer(1, 2))
    grid = Table([[img_flow, txt]], colWidths=[86 * mm, 92 * mm])
    grid.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    E += [grid, Spacer(1, 8)]

    if for_patient and r.explicacion_paciente:
        E += [Paragraph("Explicación para el paciente", st["h2"]), Paragraph(escape(r.explicacion_paciente), st["body"]),
              Spacer(1, 6)]

    firma = [
        HRFlowable(width="60%", color=colors.black, thickness=0.6, spaceBefore=18, spaceAfter=2, hAlign="RIGHT"),
        Paragraph(f"<para alignment='right'><b>{escape(doc_user.nombre if doc_user else '')}</b><br/>"
                  f"{escape(_cmp(doc_user.colegiatura if doc_user else None))} · {escape((doc_user.especialidad or '') if doc_user else '')}<br/>"
                  f"Firmado electrónicamente en RadioAsist IA el {_fmt_dt(r.firmado_en)}</para>", st["sub"]),
        Spacer(1, 10),
    ]
    notice = Table([[Paragraph(f"<b>{NOTICE}.</b> El contenido fue revisado oración por oración y firmado por el médico "
                               "responsable, quien asume el diagnóstico. La IA es una herramienta de apoyo y no reemplaza "
                               "el juicio clínico.", st["notice"])]], colWidths=[178 * mm])
    notice.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#e0a800")),
                                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fff8e1")),
                                ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    E.append(KeepTogether(firma + [notice]))

    def footer(canvas, d):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor("#666666"))
        canvas.drawString(16 * mm, 10 * mm, f"{code} · {NOTICE} · Documento confidencial (Ley 29733)")
        canvas.drawRightString(A4[0] - 16 * mm, 10 * mm, f"Página {d.page}")
        canvas.restoreState()

    doc.build(E, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()
