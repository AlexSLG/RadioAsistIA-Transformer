"""Prueba extremo a extremo contra el ai-service en ejecución (se omite si no está disponible).

  docker compose run --rm --no-deps ai-service python -m pytest -q tests      (dentro de la red de Compose)
  AI_SERVICE_URL=http://localhost:8011 pytest -q tests/test_analyze.py          (desde el host)
"""
import json
import os

import httpx
import pytest

URL = os.environ.get("AI_SERVICE_URL", "http://ai-service:8001").rstrip("/")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO = os.environ.get("DEMO_DIR", "/demo_images")
MANIFEST = os.path.join(os.environ.get("AI_DATA_DIR", "/data/ai"), "test_manifest.jsonl")


def _ready() -> bool:
    try:
        return httpx.get(f"{URL}/health/ready", timeout=5).status_code == 200
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _ready(), reason=f"ai-service no disponible en {URL}")


def _demo_image() -> bytes:
    for cand in (os.path.join(DEMO, "demo_01.jpg"), os.path.join(ROOT, "..", "demo_images", "demo_01.jpg")):
        if os.path.exists(cand):
            with open(cand, "rb") as fh:
                return fh.read()
    pytest.skip("No se encontró demo_images/demo_01.jpg (ejecute 'make index')")


@pytest.fixture(scope="module")
def result():
    r = httpx.post(f"{URL}/analyze", files={"image": ("demo.jpg", _demo_image(), "image/jpeg")}, timeout=240)
    assert r.status_code == 200, r.text
    return r.json()


def test_hallazgos(result):
    fs = result["findings"]
    assert len(fs) == 8
    for f in fs:
        assert 0.0 <= f["probability"] <= 1.0
        assert f["status"] in ("presente", "dudoso", "ausente")
        assert {"zero_shot", "rag_votes"} <= set(f["sources"])


def test_mapas_por_hallazgo_detectado(result):
    detected = {f["finding_id"] for f in result["findings"] if f["status"] in ("presente", "dudoso")}
    assert set(result["heatmaps"]) <= detected
    for k, box in result["boxes"].items():
        if box:
            assert 0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1


def test_informe_trazable(result):
    sents = result["report"]["sentences"]
    assert sents[0]["section"] == "tecnica" and sents[-1]["section"] == "impresion"
    ids = {f["finding_id"] for f in result["findings"]}
    for s in sents:
        assert s["text"]
        if s["section"] == "hallazgos":
            assert s["finding_id"] in ids
    assert result["generation_mode"] in ("llm", "template")
    assert result["report"]["disclaimer"]


def test_rag_sin_fuga_del_conjunto_de_prueba(result):
    cases = result["similar_cases"]
    assert 1 <= len(cases) <= 5
    sims = [c["similarity"] for c in cases]
    assert sims == sorted(sims, reverse=True)
    if os.path.exists(MANIFEST):
        with open(MANIFEST, encoding="utf-8") as fh:
            test_uids = {f"openi_{json.loads(line)['uid']}" for line in fh if line.strip()}
        assert not ({c["source_uid"] for c in cases} & test_uids)


def test_tiempos(result):
    t = result["timings_ms"]
    assert {"imagen_ms", "rag_casos_ms", "mapas_ms", "informe_ms", "total_ms"} <= set(t)
