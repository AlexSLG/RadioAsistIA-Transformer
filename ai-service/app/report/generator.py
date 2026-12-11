"""Generación del informe preliminar: LLM (Ollama) con contexto RAG y respaldo por plantillas.

Salida: lista de oraciones [{sentence_id, section, text, finding_id, confidence, source_case_ids, knowledge_ids}].
"""
from __future__ import annotations

import functools
import json
import logging
import os
import re
import unicodedata
import time

from .llm import OllamaClient

log = logging.getLogger("radioasist.report")

DISCLAIMER_ES = "Informe preliminar generado por IA. Requiere validación y firma del médico."
DISCLAIMER_EN = "AI-generated preliminary report. Requires physician validation and signature."

TECNICA = {
    "es": "Radiografía de tórax en proyección frontal, de calidad diagnóstica para valoración preliminar.",
    "en": "Frontal chest radiograph.",
}

SYSTEM_ES = """Eres un asistente de redacción radiológica que ayuda a un médico en un consultorio.
Redactas un INFORME PRELIMINAR de radiografía de tórax frontal, en español, que el médico revisará y firmará.
Reglas obligatorias:
1. Solo puedes describir los hallazgos de la lista HALLAZGOS DETECTADOS. No inventes hallazgos, medidas, lateralidad ni datos clínicos que no se den.
2. Escribe exactamente UNA oración por cada hallazgo detectado en el campo "hallazgos", con su finding_id.
3. Estado "presente": redacción AFIRMATIVA ("Se observa...", "Se identifica...", "compatible con..."), sin "posible" ni "no se descarta".
   Estado "dudoso": redacción PRUDENTE obligatoria ("no se descarta...", "posible...", "sugiere..."); nunca lo afirmes.
4. Si no hay hallazgos patológicos, escribe una sola oración con finding_id "normal" indicando que no se observan alteraciones agudas evidentes.
5. Usa terminología radiológica correcta en español, tono técnico y prudente. No des tratamientos ni diagnósticos definitivos.
6. "impresion" es una sola oración breve que resume los hallazgos, sin títulos ni encabezados.
7. Puedes basarte en la "oración guía" de cada hallazgo y en el conocimiento de referencia, pero no copies títulos.
8. La impresión no puede contradecir los hallazgos: si hay alguno "presente", no digas que el estudio es normal.
9. Responde únicamente con el JSON pedido (el campo "tecnica" puede ir vacío). Sigue el formato de los ejemplos."""

SYSTEM_EN = """You are a radiology report drafting assistant. Write a PRELIMINARY frontal chest X-ray report in English.
Rules: 1) Only describe findings from the DETECTED FINDINGS list; never invent findings. 2) Exactly ONE sentence per detected
finding in "hallazgos" with its finding_id. 3) "present" findings: AFFIRMATIVE wording ("There is...", "consistent with...")
without "possible"/"cannot be excluded"; "doubtful" findings: CAUTIOUS wording is mandatory ("possible...", "cannot be
excluded", "may represent"). 4) If there are no pathological findings write one sentence with finding_id "normal".
5) "impresion" is one short summary sentence that never contradicts the findings (no "normal" if any finding is present).
6) Reply only with JSON, following the format of the examples."""


# ---------------- few-shot desde la base de conocimiento ----------------
_HEDGES = {"es": ("no se descarta", "posible", "sugiere", "sugestiv", "probable", "dudos", "podría", "puede corresponder",
                  "valorar", "discret", "límite", "a correlacionar", "no concluyente"),
           "en": ("possible", "cannot be excluded", "may ", "might", "suggest", "questionable", "equivocal", "borderline",
                  "probable", "likely", "could", "not excluded", "subtle")}


@functools.lru_cache(maxsize=1)
def _kb_phrases() -> dict[str, tuple[str, str]]:
    """Frases de la sección "Redacción sugerida" de cada documento de conocimiento: {key: (presente, dudoso)}."""
    kdir = os.environ.get("KNOWLEDGE_DIR", "/app/knowledge")
    out = {}
    try:
        files = sorted(os.listdir(kdir))
    except OSError:
        return out
    for fn in files:
        if not fn.endswith(".md") or fn.startswith(("00_", "README")):
            continue
        key = fn[3:-3]
        txt = open(os.path.join(kdir, fn), encoding="utf-8").read()
        m = re.search(r"## Redacci[oó]n sugerida\s*\n(.*?)(?:\n## |\Z)", txt, re.S)
        if not m:
            continue
        quotes = re.findall(r'"([^"]+)"', m.group(1).replace("\n", " "))
        if len(quotes) >= 2:
            out[key] = (quotes[0].strip(), quotes[1].strip())
    return out


def _fewshot(cfg: dict, lang: str) -> list[tuple[str, str]]:
    """Dos ejemplos de entrada/salida: (1) un hallazgo presente + uno dudoso, (2) estudio sin hallazgos."""
    cfgk = _cfg_by_key(cfg)
    kb = _kb_phrases()
    a, b = "cardiomegalia", "derrame_pleural"
    if a not in cfgk or b not in cfgk or "normal" not in cfgk:
        return []

    def phrase(key, status):
        if lang == "es" and key in kb:
            return kb[key][0 if status == "presente" else 1]
        return _template_sentence(cfgk[key], status, lang)

    st = {"presente": "presente", "dudoso": "dudoso"} if lang == "es" else {"presente": "present", "dudoso": "doubtful"}
    hdr = "HALLAZGOS DETECTADOS:" if lang == "es" else "DETECTED FINDINGS:"
    u1 = (f"{hdr}\n- finding_id={a} | {cfgk[a]['name_es']} | estado={st['presente']} | probabilidad=0.81\n"
          f"- finding_id={b} | {cfgk[b]['name_es']} | estado={st['dudoso']} | probabilidad=0.38")
    imp1 = ("Cardiomegalia. No se descarta derrame pleural pequeño." if lang == "es"
            else "Cardiomegaly. Small pleural effusion cannot be excluded.")
    a1 = json.dumps({"tecnica": "", "hallazgos": [{"finding_id": a, "texto": phrase(a, "presente")},
                                                  {"finding_id": b, "texto": phrase(b, "dudoso")}],
                     "impresion": imp1}, ensure_ascii=False)
    u2 = f"{hdr}\n" + ("- ninguno (usar finding_id=normal)" if lang == "es" else "- none (use finding_id=normal)")
    a2 = json.dumps({"tecnica": "", "hallazgos": [{"finding_id": "normal", "texto": _template_sentence(cfgk["normal"], "presente", lang)}],
                     "impresion": cfgk["normal"].get("impression_es" if lang == "es" else "impression_en", "")},
                    ensure_ascii=False)
    return [(u1, a1), (u2, a2)]


def _wording_ok(txt: str, status: str, lang: str) -> bool:
    """Un hallazgo "dudoso" debe ir con lenguaje prudente y uno "presente" sin él (evita contradicciones)."""
    low = (txt or "").lower()
    hedged = any(h in low for h in _HEDGES[lang])
    return hedged if status == "dudoso" else not any(h in low for h in _HEDGES[lang][:2])


def _schema(allowed_ids: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "tecnica": {"type": "string"},
            "hallazgos": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"finding_id": {"type": "string", "enum": allowed_ids}, "texto": {"type": "string"}},
                    "required": ["finding_id", "texto"],
                },
            },
            "impresion": {"type": "string"},
        },
        "required": ["tecnica", "hallazgos", "impresion"],
    }


def _detected(findings: list[dict], max_n: int) -> list[dict]:
    det = [f for f in findings if f["finding_id"] != "normal" and f["status"] in ("presente", "dudoso")]
    det.sort(key=lambda f: (f["status"] != "presente", -f["probability"]))
    return det[:max_n]


def _cfg_by_key(cfg: dict) -> dict:
    return {f["key"]: f for f in cfg["findings"]}


def _template_sentence(fcfg: dict, status: str, lang: str) -> str:
    if status == "dudoso":
        return fcfg.get(f"template_{lang}_doubtful") or fcfg.get(f"template_{lang}")
    return fcfg.get(f"template_{lang}")


def _impression_template(det: list[dict], cfgk: dict, lang: str) -> str:
    if not det:
        return cfgk["normal"].get(f"impression_{lang}", "")
    parts = []
    for f in det:
        txt = cfgk[f["finding_id"]].get(f"impression_{lang}", f["name"]).rstrip(".")
        if f["status"] == "dudoso":
            txt = (f"posible {txt[0].lower() + txt[1:]}" if lang == "es" else f"possible {txt.lower()}")
        parts.append(txt)
    if lang == "en":
        return ". ".join(p[0].upper() + p[1:] for p in parts) + "."
    parts = [parts[0]] + [p[0].lower() + p[1:] for p in parts[1:]]
    joined = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " y " + parts[-1]
    joined = joined[0].upper() + joined[1:]
    return f"{joined}. Se sugiere correlación clínica y validación por el médico tratante."


def _sources_for(finding_id: str | None, similar: list[dict], knowledge: dict[str, list[dict]]) -> tuple[list, list]:
    if not finding_id:
        return [c["id"] for c in similar], []
    cases = [c["id"] for c in similar if finding_id in (c.get("labels") or [])]
    kn = [k["id"] for k in knowledge.get(finding_id, [])]
    return cases, kn


def _assemble(tecnica: str, items: list[tuple[str, str]], impresion: str, det: list[dict], findings: list[dict],
              similar: list[dict], knowledge: dict[str, list[dict]]) -> list[dict]:
    prob = {f["finding_id"]: f["probability"] for f in findings}
    sentences = []

    def add(section, text, fid):
        cases, kn = _sources_for(fid, similar, knowledge)
        sentences.append({
            "sentence_id": f"s{len(sentences) + 1}",
            "section": section,
            "text": text.strip(),
            "finding_id": fid,
            "confidence": prob.get(fid) if fid else None,
            "source_case_ids": cases,
            "knowledge_ids": kn,
        })

    add("tecnica", tecnica, None)
    for fid, text in items:
        add("hallazgos", text, fid)
    add("impresion", impresion, None)
    return sentences


def template_report(findings: list[dict], cfg: dict, similar: list[dict], knowledge: dict, lang: str = "es") -> list[dict]:
    cfgk = _cfg_by_key(cfg)
    det = _detected(findings, cfg.get("report", {}).get("max_findings_in_report", 5))
    if det:
        items = [(f["finding_id"], _template_sentence(cfgk[f["finding_id"]], f["status"], lang)) for f in det]
    else:
        nf = next((f for f in findings if f["finding_id"] == "normal"), {"status": "presente"})
        items = [("normal", _template_sentence(cfgk["normal"], "dudoso" if nf["status"] == "ausente" else "presente", lang))]
    return _assemble(TECNICA[lang], items, _impression_template(det, cfgk, lang), det, findings, similar, knowledge)


def _llm_user_prompt(det: list[dict], similar: list[dict], knowledge: dict, lang: str) -> str:
    estado_en = {"presente": "present", "dudoso": "doubtful"}
    lines = ["HALLAZGOS DETECTADOS:" if lang == "es" else "DETECTED FINDINGS:"]
    if det:
        for f in det:
            st = f["status"] if lang == "es" else estado_en[f["status"]]
            guide = f" | oración guía: \"{f['guide']}\"" if f.get("guide") else ""
            lines.append(f"- finding_id={f['finding_id']} | {f['name']} | estado={st} | probabilidad={f['probability']:.2f}{guide}")
    else:
        lines.append("- ninguno (usar finding_id=normal)" if lang == "es" else "- none (use finding_id=normal)")
    if knowledge:
        lines.append("\nCONOCIMIENTO DE REFERENCIA:" if lang == "es" else "\nREFERENCE KNOWLEDGE:")
        for fid, chunks in knowledge.items():
            for ch in chunks:
                head, _, body = ch["content"].partition("\n")
                if "redacción sugerida" in head.lower() or "suggested wording" in head.lower():
                    continue  # la redacción ya llega como "oración guía"; pasarla hacía que el modelo la copiara
                body = body.strip()  # sin el encabezado "Título — Sección"
                lines.append(f"[{fid}] {body[:450]}")
    if similar:
        lines.append("\nCASOS SIMILARES RECUPERADOS (informes reales de referencia, en inglés; úsalos solo como guía de estilo):"
                     if lang == "es" else "\nSIMILAR RETRIEVED CASES (reference reports):")
        for c in similar:
            imp = (c.get("impression") or "").strip().replace("\n", " ")[:220]
            fin = (c.get("findings_text") or "").strip().replace("\n", " ")[:260]
            lines.append(f"- caso {c['id']} (similitud {c['similarity']:.2f}, etiquetas {', '.join(c.get('labels') or []) or 'normal'}): {fin} {imp}")
    lines.append('\nDevuelve JSON: {"tecnica": "...", "hallazgos": [{"finding_id": "...", "texto": "..."}], "impresion": "..."}')
    return "\n".join(lines)


def _validate_llm(out: dict, det: list[dict], allowed: set[str]) -> tuple[list[tuple[str, str]], str, str] | None:
    if not isinstance(out, dict):
        return None
    hall = out.get("hallazgos")
    if not isinstance(hall, list):
        return None
    items, seen = [], set()
    for h in hall:
        if not isinstance(h, dict):
            continue
        fid, txt = h.get("finding_id"), _clean(h.get("texto") or "")
        if fid not in allowed or not txt or fid in seen or len(txt) > 500 or _looks_copied(txt):
            continue  # se descartan hallazgos inventados, repetidos o vacíos
        if det and fid == "normal":
            continue
        seen.add(fid)
        items.append((fid, txt))
    imp = _clean(out.get("impresion") or "")
    tec = (out.get("tecnica") or "").strip()
    if not items and det:
        return None
    if not imp:
        return None
    return items, tec, imp


_COPY_MARKERS = ("redacción sugerida", "redaccion sugerida", "si es dudos", "si es dudoso:", "lectura sistemática", " — ", "finding_id", "signos radiográficos típicos",
                 "suggested wording", "{", "}")


_SUFFIX = re.compile(r"\s*(si es dudos[oa]|if doubtful)\s*:.*$", re.I | re.S)


def _clean(txt: str) -> str:
    """Quita sufijos copiados de la guía de redacción ("Si es dudosa: ...") y comillas sobrantes."""
    return _SUFFIX.sub("", txt).strip().strip('"').strip()


def _looks_copied(txt: str) -> bool:
    """Detecta texto copiado de los encabezados del contexto (frecuente en LLM pequeños)."""
    low = (txt or "").lower()
    return len(low) < 12 or any(m in low for m in _COPY_MARKERS)


def _ngrams(txt: str, n: int = 6) -> set[tuple[str, ...]]:
    w = re.findall(r"\w+", (txt or "").lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def _copies_knowledge(txt: str, knowledge: dict, n: int = 6) -> bool:
    """La oración repite literalmente >= n palabras seguidas de un fragmento de conocimiento (definición, no lectura)."""
    g = _ngrams(txt, n)
    if not g:
        return False
    return any(g & _ngrams(ch.get("content", ""), n) for chunks in (knowledge or {}).values() for ch in chunks)


def _strip_accents(t: str) -> str:
    return unicodedata.normalize("NFD", t).encode("ascii", "ignore").decode().lower()


_NEGATIONS = {"es": ("no se observan", "no se identifican", "sin hallazgos", "sin alteraciones", "normal"),
              "en": ("no acute", "normal", "no evidence", "clear lungs")}


def _contradicts(imp: str, det: list[dict], lang: str) -> bool:
    """Impresión inválida: demasiado larga o niega hallazgos que sí se detectaron como presentes."""
    if len(imp) > 320:
        return True
    low = imp.lower()
    if any(f["status"] == "presente" for f in det) and any(n in low for n in _NEGATIONS[lang]):
        return True
    # Con hallazgos dudosos se admite "sin alteraciones agudas evidentes", pero no calificar la imagen de normal.
    normal_kw = ("imagen es normal", "radiografía normal", "estudio normal") if lang == "es" \
        else ("normal study", "normal radiograph", "image is normal")
    if det and any(k in low for k in normal_kw):
        return True
    # Un hallazgo "presente" no puede aparecer con lenguaje dudoso en la impresión ("no se descarta edema").
    present = [_strip_accents(f["name"].split()[0]) for f in det if f["status"] == "presente" and f.get("name")]
    for clause in re.split(r"[.;,]| y | and ", _strip_accents(imp)):
        if any(_strip_accents(h) in clause for h in _HEDGES[lang]) and any(w in clause for w in present):
            return True
    return False


def generate_report(findings: list[dict], cfg: dict, similar: list[dict], knowledge: dict, llm: OllamaClient | None,
                    lang: str = "es", use_llm: bool = True, timeout_s: float = 60.0) -> dict:
    """Devuelve {sentences, generation_mode, llm_info, disclaimer}."""
    cfgk = _cfg_by_key(cfg)
    det = _detected(findings, cfg.get("report", {}).get("max_findings_in_report", 5))
    info = {"model": llm.model if llm else None, "attempts": 0, "error": None, "filled_with_template": []}
    disclaimer = DISCLAIMER_ES if lang == "es" else DISCLAIMER_EN

    if use_llm and llm is not None:
        allowed = [f["finding_id"] for f in det] or ["normal"]
        system = SYSTEM_ES if lang == "es" else SYSTEM_EN
        guided = [{**f, "guide": _template_sentence(cfgk[f["finding_id"]], f["status"], lang)} for f in det]
        user = _llm_user_prompt(guided, similar, knowledge, lang)
        deadline = time.time() + timeout_s
        for attempt in range(2):  # un intento + un reintento si el JSON viene mal
            remaining = deadline - time.time()
            if remaining < 5:
                break
            info["attempts"] = attempt + 1
            try:
                # El reintento usa otra semilla y algo más de temperatura (si no, repetiría la misma salida).
                out = llm.chat_json(system, user, _schema(allowed), timeout_s=remaining,
                                    temperature=0.2 if attempt == 0 else 0.6, seed=42 + attempt * 101,
                                    examples=_fewshot(cfg, lang))
                valid = _validate_llm(out, det, set(allowed))
                if valid is None:
                    info["error"] = "Respuesta del LLM descartada por la validación (vacía, inventada o copiada del contexto)"
                    log.warning("LLM descartado (intento %d): %s", attempt + 1, str(out)[:400])
                    continue
                items, tec, imp = valid
                # Redacción coherente con el estado: dudoso => prudente; presente => afirmativa.
                stat = {f["finding_id"]: f["status"] for f in det}
                fixed = []
                for fid, txt in items:
                    if fid in stat and _copies_knowledge(txt, knowledge):
                        txt = _template_sentence(cfgk[fid], stat[fid], lang)
                        info.setdefault("copied_fixed", []).append(fid)
                    elif fid in stat and not _wording_ok(txt, stat[fid], lang):
                        txt = _template_sentence(cfgk[fid], stat[fid], lang)
                        info.setdefault("wording_fixed", []).append(fid)
                    fixed.append((fid, txt))
                items = fixed
                # Cada hallazgo detectado debe tener su oración: se completa con plantilla si falta.
                have = {fid for fid, _ in items}
                for f in det:
                    if f["finding_id"] not in have:
                        items.append((f["finding_id"], _template_sentence(cfgk[f["finding_id"]], f["status"], lang)))
                        info["filled_with_template"].append(f["finding_id"])
                order = {f["finding_id"]: i for i, f in enumerate(det)}
                items.sort(key=lambda it: order.get(it[0], 99))
                # La técnica es siempre estándar (el LLM no la redacta) y la impresión se valida.
                if _looks_copied(imp) or _contradicts(imp, det, lang) or _copies_knowledge(imp, knowledge):
                    imp = _impression_template(det, cfgk, lang)
                    info["filled_with_template"].append("impresion")
                sentences = _assemble(TECNICA[lang], items, imp, det, findings, similar, knowledge)
                info["error"] = None
                return {"sentences": sentences, "generation_mode": "llm", "llm_info": info, "disclaimer": disclaimer}
            except Exception as e:  # noqa: BLE001
                info["error"] = f"{type(e).__name__}: {e}"
                log.warning("Fallo del LLM (intento %d): %s", attempt + 1, info["error"])
                if "Timeout" in type(e).__name__ or "Connect" in type(e).__name__:
                    break
    sentences = template_report(findings, cfg, similar, knowledge, lang)
    return {"sentences": sentences, "generation_mode": "plantilla", "llm_info": info, "disclaimer": disclaimer}


# ---------------- explicación para el paciente ----------------
SIMPLE_ES = {
    "normal": "La radiografía no muestra alteraciones importantes en los pulmones ni en el corazón.",
    "cardiomegalia": "El corazón se ve más grande de lo habitual en la radiografía. Su médico le indicará si necesita más estudios.",
    "derrame_pleural": "Se observa líquido entre el pulmón y la pared del tórax (derrame pleural).",
    "consolidacion_neumonia": "Una zona del pulmón se ve más densa, lo que puede deberse a una infección como la neumonía.",
    "neumotorax": "Se observa aire fuera del pulmón (neumotórax). Es un hallazgo que necesita atención médica pronta.",
    "atelectasia": "Una pequeña parte del pulmón no se está expandiendo por completo (atelectasia).",
    "nodulo_masa": "Se ve una pequeña zona redondeada en el pulmón que conviene estudiar con más detalle.",
    "edema": "Hay signos de acumulación de líquido en los pulmones (edema).",
}

SYSTEM_EXPLAIN = """Eres un asistente que explica informes radiológicos a pacientes en lenguaje sencillo, en español.
Reglas: usa frases cortas y palabras comunes; no agregues hallazgos ni diagnósticos que no estén en el informe firmado;
no des tratamientos; termina recordando que su médico es quien interpreta el resultado y responde sus dudas.
Máximo 120 palabras."""


def explain_for_patient(report_text: str, finding_ids: list[str], llm: OllamaClient | None, timeout_s: float = 60.0) -> dict:
    if llm is not None:
        try:
            text = llm.chat_text(SYSTEM_EXPLAIN, f"Informe firmado por el médico:\n{report_text}\n\nExplícalo al paciente.",
                                 timeout_s=timeout_s)
            if text:
                return {"text": text, "mode": "llm"}
        except Exception as e:  # noqa: BLE001
            log.warning("Explicación con LLM no disponible: %s", e)
    parts = [SIMPLE_ES[f] for f in finding_ids if f in SIMPLE_ES] or [SIMPLE_ES["normal"]]
    parts.append("Su médico revisó y firmó este informe; consúltele cualquier duda sobre su resultado.")
    return {"text": " ".join(parts), "mode": "plantilla"}
