"""Pruebas unitarias del ai-service que no cargan modelos (rápidas)."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.findings import knn_votes, load_base_config, merge_config, score_findings, validate_config  # noqa: E402
from app.heatmaps import bbox_from_map, thorax_mask  # noqa: E402
from app.rag.knowledge import chunk_document, load_base_documents  # noqa: E402
from app.report import generator as gen  # noqa: E402


@pytest.fixture(scope="module")
def cfg():
    return load_base_config(os.path.join(ROOT, "config", "findings.yaml"))


def test_config_base_valida(cfg):
    assert validate_config(cfg) == []
    keys = [f["key"] for f in cfg["findings"]]
    assert "normal" in keys and "neumotorax" in keys and len(keys) == 8


def test_config_invalida_detectada(cfg):
    bad = merge_config(cfg, {"findings": [{"key": "cardiomegalia", "threshold_present": 0.2, "threshold_doubtful": 0.5}]})
    assert any("cardiomegalia" in e for e in validate_config(bad))


def test_knn_votes_ponderados():
    neigh = [{"similarity": 0.9, "labels": ["cardiomegalia"]}, {"similarity": 0.1, "labels": []}]
    v = knn_votes(neigh, ["cardiomegalia", "edema"])
    assert v["cardiomegalia"] == pytest.approx(0.9) and v["edema"] == 0.0


def test_fusion_y_estados(cfg):
    keys = [f["key"] for f in cfg["findings"]]
    zs = {k: 0.0 for k in keys}
    zs["cardiomegalia"] = 0.9
    zs["normal"] = 0.9
    res = {r["finding_id"]: r for r in score_findings(cfg, zs, {k: 0.0 for k in keys}, use_rag=False)}
    assert res["cardiomegalia"]["status"] == "presente"
    assert res["cardiomegalia"]["sources"]["rag_votes"] is None
    # Si hay patología presente, "normal" no puede quedar como presente
    assert res["normal"]["status"] != "presente"
    # Con RAG, el voto de los vecinos modifica la probabilidad según los pesos
    votes = {k: 0.0 for k in keys}
    votes["cardiomegalia"] = 1.0
    with_rag = {r["finding_id"]: r for r in score_findings(cfg, zs, votes, use_rag=True)}
    assert with_rag["cardiomegalia"]["probability"] > res["cardiomegalia"]["probability"]


def test_mascara_toracica_y_caja():
    img = np.full((300, 300), 230, np.uint8)
    img[60:250, 50:135] = 40   # "pulmón" derecho
    img[60:250, 165:250] = 40  # "pulmón" izquierdo
    mask, ok = thorax_mask(img)
    assert ok and mask.shape == img.shape
    assert mask[150, 90] > 0.8 and mask[5, 5] < 0.1
    heat = np.zeros((100, 100), np.float32)
    heat[20:40, 60:90] = 1.0
    box = bbox_from_map(heat, 0.5)
    assert box == pytest.approx([0.6, 0.2, 0.9, 0.4], abs=0.02)


def test_conocimiento_fragmentado():
    docs = load_base_documents(os.path.join(ROOT, "knowledge"))
    assert len(docs) >= 8 and all(d.get("chunks") or d.get("text") for d in docs)
    chunks = chunk_document("# T\n\n## Definición\nAlgo.\n\n## Signos\nOtra cosa.", "T")
    assert chunks == ["T — Definición\nAlgo.", "T — Signos\nOtra cosa."]


def _findings(cfg, present=(), doubtful=()):
    out = []
    for f in cfg["findings"]:
        k = f["key"]
        st = "presente" if k in present else "dudoso" if k in doubtful else "ausente"
        out.append({"finding_id": k, "name": f["name_es"], "probability": 0.8 if st == "presente" else 0.3 if st == "dudoso" else 0.05,
                    "status": st})
    return out


def test_plantilla_sin_llm(cfg):
    rep = gen.generate_report(_findings(cfg, present=["cardiomegalia"]), cfg, [], {}, None, lang="es", use_llm=False)
    secs = [s["section"] for s in rep["sentences"]]
    assert rep["generation_mode"] == "plantilla"
    assert secs[0] == "tecnica" and secs[-1] == "impresion" and "hallazgos" in secs
    assert any(s["finding_id"] == "cardiomegalia" for s in rep["sentences"])
    assert "preliminar" in rep["disclaimer"].lower()


class FakeLLM:
    model = "fake"

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = 0

    def chat_json(self, *a, **kw):
        self.calls += 1
        return self.outputs.pop(0) if self.outputs else {}


def test_llm_valido_se_usa(cfg):
    llm = FakeLLM([{"tecnica": "x", "hallazgos": [{"finding_id": "cardiomegalia", "texto": "Índice cardiotorácico aumentado."}],
                    "impresion": "Cardiomegalia."}])
    rep = gen.generate_report(_findings(cfg, present=["cardiomegalia"]), cfg, [], {}, llm, lang="es")
    assert rep["generation_mode"] == "llm"
    assert any("cardiotorácico" in s["text"] for s in rep["sentences"])
    assert rep["sentences"][0]["text"] == gen.TECNICA["es"]  # la técnica es siempre determinista


def test_llm_inventado_o_copiado_cae_a_plantilla(cfg):
    llm = FakeLLM([
        {"hallazgos": [{"finding_id": "neumotorax", "texto": "Neumotórax."}], "impresion": "Neumotórax."},  # no detectado
        {"hallazgos": [{"finding_id": "cardiomegalia", "texto": "## Redacción sugerida — copia"}], "impresion": "x"},
    ])
    rep = gen.generate_report(_findings(cfg, present=["cardiomegalia"]), cfg, [], {}, llm, lang="es")
    assert llm.calls == 2  # intento + un reintento
    assert rep["generation_mode"] == "plantilla"
    assert not any(s["finding_id"] == "neumotorax" for s in rep["sentences"])


def test_impresion_contradictoria_se_reemplaza(cfg):
    assert gen._contradicts("No se observan alteraciones agudas.", [{"status": "presente"}], "es")
    assert gen._contradicts("La imagen es normal.", [{"status": "dudoso"}], "es")
    assert not gen._contradicts("Cardiomegalia.", [{"status": "presente"}], "es")
    assert gen._clean('Opacidad lineal. Si es dudosa: "Tenue opacidad"') == "Opacidad lineal."
