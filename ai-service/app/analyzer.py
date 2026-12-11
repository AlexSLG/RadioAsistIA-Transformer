"""Pipeline completo de análisis: BiomedCLIP zero-shot + RAG kNN + linear probe + mapas de calor + informe."""
from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import threading
import time
import uuid

import numpy as np
import torch
from PIL import Image

from .config import Settings
from .device import resolve_device
from .findings import knn_votes, load_base_config, merge_config, score_findings, validate_config, zero_shot_probs
from .heatmaps import compute_heatmaps
from .probe import Probe, load_probe
from .rag.knowledge import load_base_documents
from .rag.store import RagStore
from .rag.text_embed import TextEmbedder
from .report.generator import explain_for_patient, generate_report
from .report.llm import OllamaClient
from .vision import BiomedCLIP

log = logging.getLogger("radioasist.analyzer")

STAGES = [
    ("analizando_imagen", "Analizando imagen"),
    ("buscando_casos", "Buscando casos similares"),
    ("generando_mapas", "Generando mapas de calor"),
    ("redactando_informe", "Redactando informe"),
]

FINDING_NAMES_FALLBACK = {}


class Analyzer:
    def __init__(self, settings: Settings):
        self.s = settings
        self.device_info = resolve_device(settings.device)
        self.device = self.device_info["device"]
        if settings.torch_threads > 0:
            torch.set_num_threads(settings.torch_threads)
        self.store = RagStore(settings.database_url)
        self.base_cfg = load_base_config(settings.findings_config)
        self.llm = OllamaClient(settings.ollama_base_url, settings.llm_model, settings.llm_timeout_s, settings.llm_num_ctx)
        self.clip: BiomedCLIP | None = None
        self.text: TextEmbedder | None = None
        self.probe: Probe | None = None
        self.ready = False
        self.load_error: str | None = None
        self.loaded_at: float | None = None
        self._lock = threading.Lock()
        self._prompt_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._cfg_cache: tuple[float, dict] | None = None
        self._stats_cache: tuple[float, dict | None] | None = None

    # ---------------- carga ----------------
    def load(self, with_db_retry: bool = True) -> None:
        try:
            for attempt in range(30 if with_db_retry else 1):
                try:
                    self.store.ensure_schema()
                    break
                except Exception as e:  # noqa: BLE001
                    log.warning("Base de datos no disponible aún (%s). Reintentando...", e)
                    time.sleep(2)
            self.clip = BiomedCLIP(self.s.biomedclip_model, self.device)
            self.text = TextEmbedder(self.s.text_embed_model, self.device)
            self.probe = load_probe(self.s.probe_path)
            # Calienta los embeddings de prompts con la config activa.
            self.prompt_embeddings(self.config())
            self.ready = True
            self.loaded_at = time.time()
            log.info("ai-service listo en %s.", self.device)
        except Exception as e:  # noqa: BLE001
            self.load_error = f"{type(e).__name__}: {e}"
            log.exception("Error cargando modelos")

    # ---------------- configuración ----------------
    def config(self, max_age_s: float = 3.0) -> dict:
        now = time.time()
        if self._cfg_cache and now - self._cfg_cache[0] < max_age_s:
            return self._cfg_cache[1]
        override = None
        try:
            active = self.store.active_config()
            override = active["config"] if active else None
        except Exception as e:  # noqa: BLE001
            log.debug("Sin config activa en BD: %s", e)
        cfg = merge_config(self.base_cfg, override)
        if self.s.heatmap_method:
            cfg["heatmap"]["method"] = self.s.heatmap_method
        if self.s.rag_k > 0:
            cfg["rag"]["k"] = self.s.rag_k
        self._cfg_cache = (now, cfg)
        return cfg

    def save_config(self, new_cfg: dict, user: str | None, comment: str | None) -> dict:
        merged = merge_config(self.base_cfg, new_cfg)
        errors = validate_config(merged)
        if errors:
            raise ValueError("; ".join(errors))
        version = self.store.save_config(_editable_view(merged), user, comment)
        self._cfg_cache = None
        return {"version": version, "config": self.config(max_age_s=0)}

    def set_mode(self, mode: str, user: str | None) -> dict:
        """Aplica el preset (pesos + umbrales calibrados en validación) de un modo de inferencia."""
        cfg = self.config(max_age_s=0)
        presets = cfg.get("modes") or {}
        if mode not in presets:
            raise ValueError(f"Modo sin calibrar: {mode}. Ejecute make train-probe.")
        if mode in ("probe", "ensemble") and self.probe is None:
            raise ValueError("El linear probe no está cargado (models/probe_v1.pt)")
        pr = presets[mode]
        new = _editable_view(cfg)
        new["inference"] = {**(cfg.get("inference") or {}), "mode": mode}
        new["fusion"] = dict(pr["weights"])
        for f in new["findings"]:
            t = pr["thresholds"].get(f["key"])
            if t:
                f["threshold_present"], f["threshold_doubtful"] = t["present"], t["doubtful"]
        return self.save_config(new, user, f"Modo de inferencia: {mode}")

    def zs_stats(self) -> dict | None:
        now = time.time()
        if self._stats_cache and now - self._stats_cache[0] < 30:
            return self._stats_cache[1]
        try:
            stats = self.store.get_meta("zero_shot_stats")
        except Exception:  # noqa: BLE001
            stats = None
        # Las estadísticas dependen de los prompts: si cambiaron, se recalculan sobre el índice.
        if stats and stats.get("prompts_hash") != self._prompts_hash(self.config()):
            stats = self.recompute_zs_stats()
        self._stats_cache = (now, stats)
        return stats

    @staticmethod
    def _prompts_hash(cfg: dict) -> str:
        data = [(f["key"], f["prompts"], f["negatives"]) for f in cfg["findings"]]
        return hashlib.sha1(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]

    def prompt_embeddings(self, cfg: dict) -> tuple[list[str], np.ndarray, np.ndarray]:
        keys = [f["key"] for f in cfg["findings"]]
        h = self._prompts_hash(cfg)
        if h not in self._prompt_cache:
            pos = np.stack([self.clip.prompt_embedding(f["prompts"]) for f in cfg["findings"]])
            neg = np.stack([self.clip.prompt_embedding(f["negatives"]) for f in cfg["findings"]])
            self._prompt_cache[h] = (pos, neg)
        pos, neg = self._prompt_cache[h]
        return keys, pos, neg

    def recompute_zs_stats(self) -> dict | None:
        """Media/desviación del margen zero-shot sobre el índice + prevalencia de etiquetas (sin entrenar)."""
        cfg = self.config()
        embs, labels = self.store.all_case_embeddings()
        if len(embs) < 20:
            return None
        keys, pos, neg = self.prompt_embeddings(cfg)
        margins = embs @ pos.T - embs @ neg.T
        stats = {"prompts_hash": self._prompts_hash(cfg), "n": int(len(embs))}
        for i, k in enumerate(keys):
            prev = float(np.mean([k in (l or []) for l in labels]))
            stats[k] = {"mean": float(margins[:, i].mean()), "std": float(margins[:, i].std()),
                        "prevalence": min(max(prev, 0.01), 0.9)}
        self.store.set_meta("zero_shot_stats", stats)
        self._stats_cache = (time.time(), stats)
        log.info("Estadísticas zero-shot recalculadas sobre %d casos.", len(embs))
        return stats

    # ---------------- análisis ----------------
    def embed_image(self, pil: Image.Image) -> tuple[torch.Tensor, object, np.ndarray]:
        x, pad = self.clip.prepare(pil)
        emb = self.clip.encode_image_tensor(x)[0]
        return x, pad, emb

    def score(self, emb: np.ndarray, cfg: dict, use_rag: bool = True, neighbors: list[dict] | None = None):
        keys, pos, neg = self.prompt_embeddings(cfg)
        margins = dict(zip(keys, (emb @ pos.T - emb @ neg.T).tolist()))
        zs = zero_shot_probs(margins, cfg, self.zs_stats(), self.clip.logit_scale)
        votes = None
        if use_rag:
            if neighbors is None:
                neighbors = self.store.search_cases(emb, int(cfg["rag"].get("k_votes", 15)))
            votes = knn_votes(neighbors[: int(cfg["rag"].get("k_votes", 15))], keys) if neighbors else None
        probe = self.probe.predict(emb) if (self.probe is not None and float(cfg["fusion"].get("w_probe", 0) or 0) > 0) else None
        return score_findings(cfg, zs, votes, use_rag=use_rag and votes is not None, probe=probe), neighbors or []

    def retrieve_knowledge(self, finding_ids: list[str], cfg: dict) -> dict[str, list[dict]]:
        out = {}
        per = int(cfg["rag"].get("knowledge_per_finding", 2))
        names = {f["key"]: f["name_es"] for f in cfg["findings"]}
        for fid in finding_ids:
            q = self.text.embed_queries([f"{names.get(fid, fid)}: signos radiográficos y redacción sugerida en el informe"])[0]
            chunks = self.store.search_knowledge(q, per, finding_key=fid)
            if not chunks:
                chunks = self.store.search_knowledge(q, 1)
            out[fid] = [{"id": c["id"], "doc_id": c["doc_id"], "title": c["title"], "content": c["content"],
                         "source": c["source"], "similarity": round(float(c["similarity"]), 4)} for c in chunks]
        return out

    def triage(self, image_bytes: bytes) -> dict:
        """Clasificación rápida (sin mapas ni LLM) para marcar urgencias al subir un estudio."""
        if not self.ready:
            raise RuntimeError("El modelo aún se está cargando")
        cfg = self.config()
        t0 = time.perf_counter()
        with self._lock:
            pil = Image.open(io.BytesIO(image_bytes))
            pil.load()
            _, _, emb = self.embed_image(pil)
            findings, _ = self.score(emb, cfg, use_rag=True)
        urgent = [f for f in findings if f["urgent"] and f["status"] == "presente"]
        return {"findings": [{k: f[k] for k in ("finding_id", "name", "probability", "status", "urgent")} for f in findings],
                "urgent": bool(urgent), "urgent_findings": [f["name"] for f in urgent],
                "inference_mode": (cfg.get("inference") or {}).get("mode", "zero_shot_rag"),
                "config_version": cfg.get("version", 1), "ms": int((time.perf_counter() - t0) * 1000)}

    def analyze(self, image_bytes: bytes, lang: str = "es", use_rag: bool = True, use_llm: bool = True,
                with_heatmaps: bool = True, progress=None) -> dict:
        if not self.ready:
            raise RuntimeError("El modelo aún se está cargando")
        timings: dict[str, int] = {}
        analysis_id = uuid.uuid4().hex
        cfg = self.config()
        names = {f["key"]: f["name_es"] for f in cfg["findings"]}

        def stage(i):
            if progress:
                progress(i)

        with self._lock:  # un análisis a la vez (CPU)
            t0 = time.perf_counter()
            stage(0)
            pil = Image.open(io.BytesIO(image_bytes))
            pil.load()
            x, pad, emb = self.embed_image(pil)
            timings["imagen_ms"] = int((time.perf_counter() - t0) * 1000)

            t = time.perf_counter()
            stage(1)
            k = int(cfg["rag"].get("k", 5))
            neighbors = self.store.search_cases(emb, max(k, int(cfg["rag"].get("k_votes", 15)))) if use_rag else []
            findings, _ = self.score(emb, cfg, use_rag=use_rag, neighbors=neighbors)
            similar = [_case_view(c, names) for c in neighbors[:k]]
            timings["rag_casos_ms"] = int((time.perf_counter() - t) * 1000)

            t = time.perf_counter()
            stage(2)
            heatmaps, boxes = {}, {}
            if with_heatmaps:
                cfgk = {f["key"]: f for f in cfg["findings"]}
                keys_all, pos, neg = self.prompt_embeddings(cfg)
                sel = [f["finding_id"] for f in findings
                       if f["status"] in ("presente", "dudoso") and cfgk[f["finding_id"]].get("heatmap", True)]
                idx = [keys_all.index(kk) for kk in sel]
                rel_dir = f"heatmaps/{analysis_id}"
                heatmaps, boxes = compute_heatmaps(
                    self.clip, x, pad, sel, pos[idx], neg[idx], cfg["heatmap"].get("method", "gradcam"),
                    os.path.join(self.s.images_dir, rel_dir), rel_dir,
                    float(cfg["heatmap"].get("bbox_threshold", 0.55)), float(cfg["heatmap"].get("blur_sigma", 6)),
                    gray=np.array(pil.convert("L")), use_mask=bool(cfg["heatmap"].get("thorax_mask", True)))
            timings["mapas_ms"] = int((time.perf_counter() - t) * 1000)

        t = time.perf_counter()
        stage(3)
        detected = [f["finding_id"] for f in findings if f["finding_id"] != "normal" and f["status"] in ("presente", "dudoso")]
        knowledge = self.retrieve_knowledge(detected or ["normal"], cfg) if use_rag else {}
        timings["rag_conocimiento_ms"] = int((time.perf_counter() - t) * 1000)
        t = time.perf_counter()
        rep = generate_report(findings, cfg, similar if use_rag else [], knowledge, self.llm, lang=lang,
                              use_llm=use_llm, timeout_s=self.s.llm_timeout_s)
        timings["informe_ms"] = int((time.perf_counter() - t) * 1000)
        timings["total_ms"] = int((time.perf_counter() - t0) * 1000)

        return {
            "analysis_id": analysis_id,
            "model_version": self.s.model_version,
            "config_version": cfg.get("version", 1),
            "inference_mode": (cfg.get("inference") or {}).get("mode", "zero_shot_rag"),
            "probe_version": self.probe.version if self.probe else None,
            "device": self.device,
            "findings": findings,
            "heatmaps": heatmaps,
            "boxes": boxes,
            "similar_cases": similar,
            "knowledge": [c for chunks in knowledge.values() for c in chunks],
            "report": {"sentences": rep["sentences"], "disclaimer": rep["disclaimer"], "lang": lang},
            "generation_mode": rep["generation_mode"],
            "llm": {**rep["llm_info"], "model": self.llm.model},
            "timings_ms": timings,
            "image_size": [pad.orig_w, pad.orig_h],
        }

    # ---------------- mantenimiento ----------------
    def index_knowledge(self, include_uploaded: bool = True) -> dict:
        docs = load_base_documents(self.s.knowledge_dir)
        total = 0
        for d in docs:
            embs = self.text.embed_passages(d["chunks"])
            total += self.store.replace_knowledge(d["doc_id"], [
                {"finding_key": d["finding_key"], "title": d["title"], "chunk_index": i, "content": ch,
                 "source": d["source"], "origin": "base", "embedding": e}
                for i, (ch, e) in enumerate(zip(d["chunks"], embs))])
        reembedded = 0
        if include_uploaded:
            uploaded = self.store.uploaded_knowledge_texts()
            by_doc: dict[str, list[dict]] = {}
            for r in uploaded:
                by_doc.setdefault(r["doc_id"], []).append(r)
            for doc_id, rows in by_doc.items():
                embs = self.text.embed_passages([r["content"] for r in rows])
                reembedded += self.store.replace_knowledge(doc_id, [{**r, "embedding": e} for r, e in zip(rows, embs)])
        return {"base_docs": len(docs), "base_chunks": total, "uploaded_chunks": reembedded}

    def add_knowledge_document(self, doc_id: str, title: str, text: str, finding_key: str | None, source: str | None) -> dict:
        from .rag.knowledge import chunk_document, parse_document
        meta, body = parse_document(text, title)
        chunks = chunk_document(body, meta.get("title", title))
        if not chunks:
            raise ValueError("El documento no tiene contenido indexable")
        embs = self.text.embed_passages(chunks)
        n = self.store.replace_knowledge(doc_id, [
            {"finding_key": meta.get("finding_key", finding_key), "title": meta.get("title", title), "chunk_index": i,
             "content": ch, "source": source or "Documento subido por el Administrador", "origin": "subido",
             "embedding": e} for i, (ch, e) in enumerate(zip(chunks, embs))])
        return {"doc_id": doc_id, "chunks": n}

    def add_validated_case(self, source_uid: str, image_rel_path: str, report_text: str, impression: str,
                           labels: list[str]) -> dict:
        path = os.path.join(self.s.images_dir, image_rel_path)
        if not os.path.abspath(path).startswith(os.path.abspath(self.s.images_dir)):
            raise ValueError("Ruta de imagen inválida")
        pil = Image.open(path)
        pil.load()
        _, _, emb = self.embed_image(pil)
        self.store.upsert_cases([{
            "source_uid": source_uid, "source": "RadioAsist (validado por médico)", "license": "uso interno",
            "origin": "validado", "image_path": image_rel_path, "findings_text": report_text, "impression": impression,
            "report_lang": "es", "labels": labels, "raw_labels": ";".join(labels), "embedding": emb}])
        return {"source_uid": source_uid, "indexed": True}

    def explain(self, report_text: str, finding_ids: list[str]) -> dict:
        st = self.llm.status()
        return explain_for_patient(report_text, finding_ids, self.llm if st.get("model_available") else None,
                                   timeout_s=self.s.llm_timeout_s)


def _case_view(c: dict, names: dict) -> dict:
    labels = c.get("labels") or []
    return {
        "id": c["id"], "source_uid": c["source_uid"], "source": c["source"], "license": c.get("license"),
        "origin": c.get("origin"), "image_path": c.get("image_path"), "similarity": round(float(c["similarity"]), 4),
        "labels": labels, "labels_es": [names.get(l, l) for l in labels] or [names.get("normal", "normal")],
        "findings_text": c.get("findings_text"), "impression": c.get("impression"), "report_lang": c.get("report_lang"),
    }


def _editable_view(cfg: dict) -> dict:
    """Solo lo editable por el Administrador se guarda como override versionado."""
    return {
        "fusion": cfg.get("fusion", {}),
        "inference": cfg.get("inference", {}),
        "modes": cfg.get("modes", {}),
        "urgent": cfg.get("urgent", {}),
        "zero_shot": cfg.get("zero_shot", {}),
        "rag": cfg.get("rag", {}),
        "heatmap": cfg.get("heatmap", {}),
        "findings": [{k: f[k] for k in ("key", "name_es", "threshold_present", "threshold_doubtful", "prompts", "negatives")}
                     for f in cfg["findings"]],
    }
