"""Asistente conversacional RAG para el médico (panel lateral de la pantalla de análisis).

Responde en español a partir de (1) fragmentos de la base de conocimiento recuperados por similitud con la pregunta
y (2) los casos similares y hallazgos del análisis actual, citando las fuentes como [C1] (conocimiento) y
[K1] (casos). Si el LLM no está disponible, devuelve una respuesta extractiva con los fragmentos más relevantes.
"""
from __future__ import annotations

import logging
import re
import time

log = logging.getLogger("radioasist.chat")

DISCLAIMER = ("Respuesta generada por IA a partir de la base de conocimiento y de casos de referencia. "
              "Es un apoyo para la consulta y no reemplaza el juicio clínico del médico.")

SYSTEM = """Eres un asistente de consulta para un médico que revisa una radiografía de tórax en un consultorio.
Responde SIEMPRE en español, de forma breve (máximo 6 oraciones), técnica y prudente.
Reglas:
1. Usa solo la información de CONOCIMIENTO y CASOS SIMILARES que se te da. Si no alcanza, dilo claramente.
2. Termina CADA oración con la cita de la fuente que usa: [C1], [C2] para conocimiento y [K1], [K2] para casos.
   Formato (solo la forma, no el contenido): "<dato tomado de un fragmento de conocimiento> [C1]. <dato tomado de un
   caso similar> [K2]."
3. No inventes datos del paciente, medidas ni tratamientos. No des un diagnóstico definitivo: sugiere correlación clínica.
4. Los casos similares son informes reales en inglés de otros pacientes: úsalos como referencia, no como datos de este paciente.
5. Los hallazgos AUSENTES del análisis actual no están en esta radiografía: no los presentes como hallazgos ni como
   complicaciones de este paciente (solo puedes mencionarlos como diagnóstico diferencial o signo a vigilar)."""


def _context(question: str, findings: list[dict], chunks: list[dict], cases: list[dict]) -> str:
    det = [f"{f.get('name')} ({f.get('status')}, {float(f.get('probability', 0)):.0%})" for f in findings
           if f.get("status") in ("presente", "dudoso")]
    absent = [str(f.get("name")) for f in findings if f.get("status") == "ausente" and f.get("finding_id") != "normal"]
    L = ["HALLAZGOS DEL ANÁLISIS ACTUAL: " + ("; ".join(det) if det else "sin hallazgos patológicos detectados")]
    if absent:
        L.append("HALLAZGOS AUSENTES (no detectados en esta radiografía): " + ", ".join(absent))
    L.append("\nCONOCIMIENTO:")
    for i, c in enumerate(chunks, 1):
        body = c["content"].partition("\n")[2].strip() or c["content"]
        L.append(f"[C{i}] ({c['title']}) {body[:600]}")
    if cases:
        L.append("\nCASOS SIMILARES:")
        for i, c in enumerate(cases, 1):
            txt = " ".join(x for x in ((c.get("findings_text") or "").strip(), (c.get("impression") or "").strip()) if x)
            L.append(f"[K{i}] (similitud {float(c.get('similarity', 0)):.2f}; etiquetas: "
                     f"{', '.join(c.get('labels_es') or c.get('labels') or []) or 'normal'}) {txt[:300]}")
    L.append(f"\nPREGUNTA DEL MÉDICO: {question}")
    return "\n".join(L)


def _grams(txt: str, n: int = 5) -> set[tuple[str, ...]]:
    w = re.findall(r"\w+", (txt or "").lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def attribute(text: str, sources: list[dict], full_texts: dict[str, str]) -> str:
    """Añade la cita a las oraciones que reproducen un fragmento recuperado (>= 5 palabras seguidas) y no la llevan.
    Los LLM pequeños suelen usar el contexto sin citarlo; así la trazabilidad no depende de que recuerde hacerlo."""
    grams = {s["ref"]: _grams(full_texts.get(s["ref"], s["texto"])) for s in sources}
    out = []
    for line in text.split("\n"):
        parts = re.split(r"(?<=[.!?])\s+", line)
        fixed = []
        for sent in parts:
            if sent and not re.search(r"\[[CK]\d+\]", sent):
                g = _grams(sent)
                best = max(grams, key=lambda r: len(g & grams[r]), default=None)
                if best and len(g & grams[best]) >= 1:
                    end = re.search(r"[.!?]$", sent)
                    sent = (sent[:-1] + f" [{best}]" + sent[-1]) if end else f"{sent} [{best}]"
            fixed.append(sent)
        out.append(" ".join(fixed))
    return "\n".join(out)


def answer(an, question: str, findings: list[dict], cases: list[dict], history: list[dict] | None = None,
           timeout_s: float = 60.0) -> dict:
    t0 = time.perf_counter()
    question = (question or "").strip()[:600]
    if len(question) < 3:
        raise ValueError("Escriba una pregunta")
    # Recuperación: la pregunta + los hallazgos detectados mejoran la búsqueda de conocimiento.
    det_names = [f.get("name") for f in findings if f.get("status") in ("presente", "dudoso")]
    q = an.text.embed_queries([question + (" | " + ", ".join(det_names) if det_names else "")])[0]
    chunks = [c for c in an.store.search_knowledge(q, 4)]
    cases = (cases or [])[:3]
    sources = ([{"ref": f"C{i}", "tipo": "conocimiento", "titulo": c["title"], "fuente": c.get("source"),
                 "texto": c["content"][:400], "similitud": round(float(c["similarity"]), 3)} for i, c in enumerate(chunks, 1)]
               + [{"ref": f"K{i}", "tipo": "caso", "titulo": f"Caso {c.get('source_uid') or c.get('id')}",
                   "fuente": c.get("source"), "texto": (c.get("impression") or c.get("findings_text") or "")[:300],
                   "similitud": c.get("similarity")} for i, c in enumerate(cases, 1)])
    prompt = _context(question, findings, chunks, cases)
    if history:
        prev = "\n".join(f"{'Médico' if h.get('role') == 'user' else 'Asistente'}: {str(h.get('content', ''))[:300]}"
                         for h in history[-4:])
        prompt = f"CONVERSACIÓN PREVIA:\n{prev}\n\n{prompt}"
    mode, text, error = "llm", None, None
    try:
        st = an.llm.status()
        if not st.get("model_available"):
            raise RuntimeError("LLM no disponible")
        text = an.llm.chat_text(SYSTEM, prompt, timeout_s=timeout_s, temperature=0.2, num_predict=380)
        # Solo se conservan citas que existen en las fuentes.
        valid = {s["ref"] for s in sources}
        text = re.sub(r"\[([CK]\d+)\]", lambda m: m.group(0) if m.group(1) in valid else "", text).strip()
        full = {f"C{i}": c["content"] for i, c in enumerate(chunks, 1)}
        full.update({f"K{i}": " ".join(x for x in (c.get("findings_text") or "", c.get("impression") or "") if x)
                     for i, c in enumerate(cases, 1)})
        text = attribute(text, sources, full)
        if len(text) < 10:
            raise RuntimeError("Respuesta vacía del LLM")
    except Exception as e:  # noqa: BLE001
        error = f"{type(e).__name__}: {e}"
        log.warning("Chat sin LLM (%s): respuesta extractiva", error)
        mode = "extractivo"
        parts = [f"[C{i}] {c['content'].partition(chr(10))[2].strip()[:260]}" for i, c in enumerate(chunks[:2], 1)]
        text = ("No se pudo generar una respuesta redactada; estos son los fragmentos de conocimiento más relevantes:\n"
                + "\n".join(parts)) if parts else "No se encontró información relevante en la base de conocimiento."
    used = set(re.findall(r"\[([CK]\d+)\]", text))
    if mode == "llm" and not used and chunks:
        text += "\n\nFuentes consultadas: " + ", ".join(f"[C{i}] {c['title']}" for i, c in enumerate(chunks[:3], 1))
    return {"answer": text, "sources": [dict(s, citada=s["ref"] in used) for s in sources], "mode": mode,
            "error": error, "disclaimer": DISCLAIMER, "ms": int((time.perf_counter() - t0) * 1000)}
