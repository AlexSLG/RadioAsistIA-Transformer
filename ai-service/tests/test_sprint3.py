"""Pruebas unitarias del Sprint 3 (sin cargar BiomedCLIP): partición, linear probe, fusión de 3 fuentes,
métricas/umbrales, redacción "dudoso"/"presente" y few-shot."""
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.batch import combine, rag_votes_batch  # noqa: E402
from app.findings import knn_votes, load_base_config, merge_config, score_findings, validate_config  # noqa: E402
from app.metrics import auc_macro, bootstrap_ci, calibrate_thresholds, classification_report  # noqa: E402
from app.probe import Probe, ProbeHead  # noqa: E402
from app.report import generator as gen  # noqa: E402
from indexer.splits import stratified_val  # noqa: E402


@pytest.fixture(scope="module")
def cfg():
    return load_base_config(os.path.join(ROOT, "config", "findings.yaml"))


def test_validacion_estratificada_determinista_y_sin_solape():
    rows = [{"uid": str(i), "labels": (["neumotorax"] if i % 50 == 0 else ["cardiomegalia"] if i % 3 == 0 else [])}
            for i in range(1000)]
    keys = ["normal", "cardiomegalia", "neumotorax"]
    v1 = stratified_val(rows, keys, 42, 0.15)
    v2 = stratified_val(rows, keys, 42, 0.15)
    assert v1 == v2  # misma semilla -> misma partición
    assert 130 <= len(v1) <= 170
    # El hallazgo raro (20 casos) queda representado en validación (~15 %)
    rare = {r["uid"] for r in rows if "neumotorax" in r["labels"]}
    assert 2 <= len(rare & v1) <= 4


def test_probe_head_y_checkpoint_roundtrip():
    keys = ["a", "b", "c"]
    torch.manual_seed(0)
    head = ProbeHead("mlp", 3, hidden=16, dropout=0.3)
    ck = {"keys": keys, "arch": "mlp", "state_dict": head.state_dict(), "mean": [0.0] * 512, "std": [1.0] * 512,
          "hparams": {"hidden": 16, "dropout": 0.3}, "thresholds": {k: {"present": 0.5, "doubtful": 0.3} for k in keys}}
    p = Probe(ck)
    x = np.random.default_rng(0).normal(size=(4, 512)).astype(np.float32)
    out = p.predict_batch(x)
    assert out.shape == (4, 3) and np.all((out > 0) & (out < 1))
    assert p.predict_batch(x) == pytest.approx(out)  # modo evaluación: sin dropout, determinista
    assert set(p.predict(x[0])) == set(keys)


def test_fusion_tres_fuentes_y_renormalizacion(cfg):
    keys = [f["key"] for f in cfg["findings"]]
    c = merge_config(cfg, {"fusion": {"w_zero_shot": 0.2, "w_rag": 0.3, "w_probe": 0.5}})
    assert validate_config(c) == []
    zs = {k: 0.2 for k in keys}
    votes = {k: 0.4 for k in keys}
    probe = {k: 0.8 for k in keys}
    r = {x["finding_id"]: x for x in score_findings(c, zs, votes, probe=probe)}
    assert r["edema"]["probability"] == pytest.approx(0.2 * 0.2 + 0.3 * 0.4 + 0.5 * 0.8, abs=1e-4)
    assert r["edema"]["sources"]["w_probe"] == pytest.approx(0.5)
    # Sin probe cargado: se excluye su peso y se renormaliza el resto
    r2 = {x["finding_id"]: x for x in score_findings(c, zs, votes, probe=None)}
    assert r2["edema"]["probability"] == pytest.approx((0.2 * 0.2 + 0.3 * 0.4) / 0.5, abs=1e-4)
    assert r2["edema"]["sources"]["probe"] is None
    # Urgencia configurable por el Administrador
    c3 = merge_config(cfg, {"urgent": {"findings": ["cardiomegalia"]}})
    r3 = {x["finding_id"]: x for x in score_findings(c3, zs, votes)}
    assert r3["cardiomegalia"]["urgent"] is True and r3["neumotorax"]["urgent"] is False


def test_modo_invalido_rechazado(cfg):
    bad = merge_config(cfg, {"inference": {"mode": "magia"}})
    assert any("modo" in e for e in validate_config(bad))


def test_votos_rag_por_lote_igual_a_knn_votes():
    rng = np.random.default_rng(1)
    idx = rng.normal(size=(50, 512)).astype(np.float32)
    idx /= np.linalg.norm(idx, axis=1, keepdims=True)
    y = (rng.random((50, 2)) < 0.3).astype(int)
    q = idx[:3] + 0.01
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    batch = rag_votes_batch(q, idx, y, k=7)
    for i in range(3):
        sims = idx @ q[i]
        nn = np.argsort(-sims)[:7]
        neigh = [{"similarity": float(sims[j]), "labels": [k for k, v in zip(["a", "b"], y[j]) if v]} for j in nn]
        v = knn_votes(neigh, ["a", "b"])
        assert batch[i] == pytest.approx([v["a"], v["b"]], abs=1e-5)
    src = {"zero_shot": np.full((3, 2), 0.2), "rag": batch, "probe": None}
    assert combine(src, {"w_zero_shot": 1, "w_rag": 0, "w_probe": 1}) == pytest.approx(np.full((3, 2), 0.2))


def test_umbrales_en_validacion_y_bootstrap():
    rng = np.random.default_rng(0)
    y = (rng.random((300, 2)) < 0.2).astype(int)
    p = np.clip(y * 0.5 + rng.random((300, 2)) * 0.5, 0, 1)
    thr = calibrate_thresholds(y, p, ["a", "b"])
    assert all(0 < thr[k]["doubtful"] <= thr[k]["present"] < 1 for k in thr)
    rep = classification_report(y, p, ["a", "b"], thr)
    assert rep["auc_macro"] == pytest.approx(auc_macro(y, p), abs=1e-4) and rep["f1_macro"] > 0.5
    ci = bootstrap_ci(y, p, ["a", "b"], thr, n=200, seed=1)
    assert ci["auc_macro_ci95"][0] <= rep["auc_macro"] <= ci["auc_macro_ci95"][1]
    assert ci == bootstrap_ci(y, p, ["a", "b"], thr, n=200, seed=1)  # semilla fija -> reproducible


def test_redaccion_dudoso_y_presente():
    assert gen._wording_ok("No se descarta derrame pleural pequeño.", "dudoso", "es")
    assert not gen._wording_ok("Derrame pleural derecho.", "dudoso", "es")
    assert gen._wording_ok("Silueta cardíaca aumentada, compatible con cardiomegalia.", "presente", "es")
    assert not gen._wording_ok("Posible cardiomegalia.", "presente", "es")
    assert gen._wording_ok("Small effusion cannot be excluded.", "dudoso", "en")


def test_fewshot_desde_la_base_de_conocimiento(cfg, monkeypatch):
    monkeypatch.setenv("KNOWLEDGE_DIR", os.path.join(ROOT, "knowledge"))
    gen._kb_phrases.cache_clear()
    kb = gen._kb_phrases()
    assert "cardiomegalia" in kb and "derrame_pleural" in kb
    shots = gen._fewshot(cfg, "es")
    assert len(shots) == 2
    assert kb["cardiomegalia"][0] in shots[0][1] and kb["derrame_pleural"][1] in shots[0][1]
    assert '"finding_id": "normal"' in shots[1][1]
    gen._kb_phrases.cache_clear()


def test_llm_con_redaccion_incoherente_se_corrige(cfg):
    class FakeLLM:
        model = "fake"

        def chat_json(self, *a, **k):
            return {"tecnica": "", "hallazgos": [{"finding_id": "derrame_pleural", "texto": "Derrame pleural derecho evidente."}],
                    "impresion": "Derrame pleural."}
    findings = [{"finding_id": "derrame_pleural", "name": "Derrame pleural", "probability": 0.35, "status": "dudoso",
                 "urgent": True}]
    rep = gen.generate_report(findings, cfg, [], {}, FakeLLM(), lang="es")
    assert rep["generation_mode"] == "llm"
    hall = [s for s in rep["sentences"] if s["section"] == "hallazgos"]
    assert gen._wording_ok(hall[0]["text"], "dudoso", "es")  # se reemplazó por la plantilla prudente
    assert rep["llm_info"].get("wording_fixed") == ["derrame_pleural"]


def test_impresion_dudosa_sobre_hallazgo_presente_es_contradiccion():
    det = [{"finding_id": "edema", "name": "Edema pulmonar", "status": "presente", "probability": 0.7},
           {"finding_id": "cardiomegalia", "name": "Cardiomegalia", "status": "presente", "probability": 0.8}]
    assert gen._contradicts("Cardiomegalia y edema pulmonar. No se descarta edema pulmonar.", det, "es")
    assert not gen._contradicts("Cardiomegalia con signos de edema pulmonar.", det, "es")
    dud = [{"finding_id": "edema", "name": "Edema pulmonar", "status": "dudoso", "probability": 0.4}]
    assert not gen._contradicts("No se descarta edema pulmonar leve.", dud, "es")


def test_oracion_copiada_del_conocimiento_se_detecta():
    kb = {"edema": [{"id": 1, "content": "Edema — Signos\\nEdema intersticial: líneas B de Kerley, engrosamiento peribronquial y borrosidad hiliar."}]}
    assert gen._copies_knowledge("Edema intersticial: líneas B de Kerley, engrosamiento peribronquial y borrosidad hiliar.", kb)
    assert not gen._copies_knowledge("Signos de edema pulmonar intersticial con redistribución vascular.", kb)


def test_chat_atribuye_citas_por_coincidencia_textual():
    from app.report.chat import attribute
    src = [{"ref": "C1", "texto": "x"}, {"ref": "K1", "texto": "y"}]
    full = {"C1": "Índice cardiotorácico mayor de 0,5 en proyección posteroanterior con buena inspiración.",
            "K1": "Mild cardiomegaly. No pleural effusion."}
    out = attribute("El índice cardiotorácico mayor de 0,5 en proyección posteroanterior apoya el hallazgo. "
                    "Se sugiere correlación clínica.", src, full)
    assert "posteroanterior apoya el hallazgo [C1]." in out
    assert out.endswith("Se sugiere correlación clínica.")  # sin coincidencia: no se inventa cita
    assert attribute("Ya citado [K1].", src, full) == "Ya citado [K1]."
