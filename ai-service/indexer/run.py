"""Indexer de RadioAsist IA (job de una sola ejecución).

  python -m indexer.run --all            # conocimiento + casos + estadísticas + demo
  python -m indexer.run --knowledge      # solo documentos de conocimiento
  python -m indexer.run --cases [--reset]

- Lee el dataset de Hugging Face en *streaming* (HfFileSystem + lectura columnar de parquet): solo se
  descargan las columnas necesarias (se omiten las radiografías laterales) y no se guarda el dataset.
- Se queda con TODAS las proyecciones frontales válidas y hace la partición formal entrenamiento/validación/prueba
  (ver indexer/splits.py): entrenamiento = índice RAG; validación y prueba nunca se indexan.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import logging
import os
import shutil
import sys
import tempfile
import time

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, hf_hub_download
from PIL import Image

from app.analyzer import Analyzer
from app.config import get_settings
from indexer import splits

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("radioasist.indexer")

COLUMNS = ["uid", "MeSH", "Problems", "findings", "impression", "indication", "img_frontal"]
LICENSE = {"ykumards/open-i": "CC BY-ND 4.0 (Indiana University Chest X-ray Collection / OpenI, NLM)"}
INDEX_SIDE, TEST_SIDE = 384, 512


def label_terms(cfg: dict) -> dict[str, set[str]]:
    return {f["key"]: {t.lower() for t in f.get("dataset_terms", [])} for f in cfg["findings"]}


def map_labels(problems: str | None, mesh: str | None, terms: dict[str, set[str]]) -> list[str] | None:
    """Etiquetas de RadioAsist a partir de Problems/MeSH de Open-I. None = sin indexación (se descarta)."""
    probs = [p.strip() for p in (problems or "").split(";") if p.strip()]
    if not probs or any(p.lower() == "no indexing" for p in probs):
        return None
    tokens = {p.lower() for p in probs}
    for m in (mesh or "").split(";"):
        m = m.strip()
        if m:
            tokens.add(m.split("/")[0].strip().lower())
            tokens.add(m.lower())
    labels = [k for k, ts in terms.items() if k != "normal" and tokens & ts]
    if not labels and {p.lower() for p in probs} == {"normal"}:
        labels = ["normal"]
    return labels


def is_test(uid: str, seed: int, frac: float) -> bool:
    h = int(hashlib.md5(f"{seed}:{uid}".encode()).hexdigest(), 16) % 10_000
    return h < frac * 10_000


def resize(img_bytes: bytes, side: int) -> Image.Image:
    im = Image.open(io.BytesIO(img_bytes))
    im.load()
    if im.mode not in ("L", "RGB"):
        im = im.convert("L")
    im.thumbnail((side, side), Image.LANCZOS)
    return im


def iter_rows(dataset: str, mode: str):
    fs = HfFileSystem()
    files = sorted(fs.glob(f"datasets/{dataset}/data/*.parquet")) or sorted(fs.glob(f"datasets/{dataset}/**/*.parquet"))
    if not files:
        raise RuntimeError(f"No se encontraron archivos parquet en {dataset}")
    log.info("Dataset %s: %d archivos parquet", dataset, len(files))
    for path in files:
        log.info("Leyendo %s (%s)", path, mode)
        tmpdir = None
        try:
            if mode == "download":
                tmpdir = tempfile.mkdtemp(prefix="radioasist_")
                rel = path.split(f"datasets/{dataset}/", 1)[1]
                local = hf_hub_download(dataset, rel, repo_type="dataset", cache_dir=tmpdir)
                fh = open(local, "rb")
            else:
                fh = fs.open(path, "rb", block_size=32 * 2**20)
            with fh:
                pf = pq.ParquetFile(fh)
                cols = [c for c in COLUMNS if c in pf.schema_arrow.names]
                for batch in pf.iter_batches(batch_size=32, columns=cols):
                    yield from batch.to_pylist()
        finally:
            if tmpdir:
                shutil.rmtree(tmpdir, ignore_errors=True)


def index_cases(an: Analyzer, reset: bool, mode: str) -> dict:
    s = an.s
    cfg = an.base_cfg
    terms = label_terms(cfg)
    n_index, n_test = s.n_index_samples, s.n_test_samples
    frac = n_test / max(n_index + n_test, 1)
    source = s.hf_dataset
    if reset:
        log.info("Borrando casos previos de %s: %d", source, an.store.delete_cases(source))
    existing = an.store.existing_case_uids(source)
    rag_dir = os.path.join(s.images_dir, "rag")
    test_dir = os.path.join(s.images_dir, "test")
    os.makedirs(rag_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)
    os.makedirs(s.ai_data_dir, exist_ok=True)

    n_idx, n_tst, skipped, pending, test_rows = len(existing), 0, 0, [], []
    label_counts_idx: dict[str, int] = {}
    label_counts_test: dict[str, int] = {}
    t0 = time.time()

    def flush():
        if not pending:
            return
        embs = an.clip.encode_images([p.pop("_img") for p in pending])
        for p, e in zip(pending, embs):
            p["embedding"] = e
        an.store.upsert_cases(pending)
        pending.clear()

    for row in iter_rows(source, mode):
        if n_idx >= n_index and n_tst >= n_test:
            break
        uid = str(row.get("uid"))
        img = row.get("img_frontal")
        if not img:
            skipped += 1
            continue
        labels = map_labels(row.get("Problems"), row.get("MeSH"), terms)
        if labels is None or not ((row.get("findings") or "").strip() or (row.get("impression") or "").strip()):
            skipped += 1
            continue
        if is_test(uid, s.seed, frac):
            if n_tst >= n_test:
                continue
            rel = f"test/openi_{uid}.jpg"
            resize(img, TEST_SIDE).convert("L").save(os.path.join(s.images_dir, rel), quality=92)
            test_rows.append({"uid": uid, "image_path": rel, "labels": labels, "findings": row.get("findings") or "",
                              "impression": row.get("impression") or "", "problems": row.get("Problems"),
                              "mesh": row.get("MeSH")})
            for l in labels:
                label_counts_test[l] = label_counts_test.get(l, 0) + 1
            n_tst += 1
            continue
        if n_idx >= n_index or f"openi_{uid}" in existing:
            if f"openi_{uid}" in existing:
                for l in labels:
                    label_counts_idx[l] = label_counts_idx.get(l, 0) + 1
            continue
        rel = f"rag/openi_{uid}.jpg"
        im = resize(img, INDEX_SIDE).convert("L")
        im.save(os.path.join(s.images_dir, rel), quality=90)
        pending.append({"source_uid": f"openi_{uid}", "source": source, "license": LICENSE.get(source, "ver dataset"),
                        "origin": "dataset", "image_path": rel, "findings_text": row.get("findings") or "",
                        "impression": row.get("impression") or "", "report_lang": "en", "labels": labels,
                        "raw_labels": row.get("Problems"), "_img": im})
        for l in labels:
            label_counts_idx[l] = label_counts_idx.get(l, 0) + 1
        n_idx += 1
        if len(pending) >= 32:
            flush()
            log.info("Indexados %d/%d · prueba %d/%d · %.0fs", n_idx, n_index, n_tst, n_test, time.time() - t0)
    flush()

    manifest = os.path.join(s.ai_data_dir, "test_manifest.jsonl")
    with open(manifest, "w", encoding="utf-8") as f:
        for r in test_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    log.info("Conjunto de prueba (no indexado): %d imágenes -> %s", len(test_rows), manifest)
    return {"indexed": n_idx, "test": n_tst, "skipped": skipped, "label_counts_index": label_counts_idx,
            "label_counts_test": label_counts_test, "seconds": round(time.time() - t0, 1)}


def pick_demo(an: Analyzer, n: int) -> list[dict]:
    manifest = os.path.join(an.s.ai_data_dir, "test_manifest.jsonl")
    if not os.path.exists(manifest):
        return []
    rows = [json.loads(l) for l in open(manifest, encoding="utf-8")]
    order = ["cardiomegalia", "derrame_pleural", "consolidacion_neumonia", "neumotorax", "edema", "atelectasia",
             "nodulo_masa", "normal", "normal", "cardiomegalia", "derrame_pleural", "normal"]
    chosen, used = [], set()
    for key in order:
        if len(chosen) >= n:
            break
        cand = [r for r in rows if key in r["labels"] and r["uid"] not in used and len(r["impression"]) > 10]
        # Preferir casos "limpios" (pocas etiquetas) para que la demo sea clara.
        cand.sort(key=lambda r: (len(r["labels"]), r["uid"]))
        if cand:
            chosen.append(cand[0])
            used.add(cand[0]["uid"])
    for r in rows:
        if len(chosen) >= n:
            break
        if r["uid"] not in used:
            chosen.append(r)
            used.add(r["uid"])
    # Caso extra para mostrar el triaje URGENTE (cardiomegalia + edema reales, detectados como "presente" por el
    # ensamble). Se fija por uid para que la demo sea reproducible; si no está en la prueba, se omite.
    urgent_uid = os.environ.get("DEMO_URGENT_UID", "2570")
    extra = next((r for r in rows if r["uid"] == urgent_uid and r["uid"] not in used), None)
    if extra:
        chosen.append(extra)
    names = {f["key"]: f["name_es"] for f in an.base_cfg["findings"]}
    os.makedirs(an.s.demo_dir, exist_ok=True)
    for old in os.listdir(an.s.demo_dir):
        if old.startswith("demo_") and old.endswith(".jpg"):
            os.remove(os.path.join(an.s.demo_dir, old))
    lines = ["# Radiografías de demostración", "",
             "Imágenes del **conjunto de prueba** de Open-I (no están en el índice RAG, así que no hay fuga de datos).",
             "Licencia: CC BY-ND 4.0 — Indiana University Chest X-ray Collection (OpenI, U.S. National Library of Medicine).",
             "Uso exclusivamente académico. Datos desidentificados por la fuente.", "",
             "| Archivo | Etiquetas de referencia (Open-I) | Impresión original (inglés) |", "|---|---|---|"]
    out = []
    for i, r in enumerate(chosen, 1):
        name = f"demo_{i:02d}.jpg"
        shutil.copy(os.path.join(an.s.images_dir, r["image_path"]), os.path.join(an.s.demo_dir, name))
        labels = ", ".join(names.get(l, l) for l in r["labels"])
        imp = r["impression"].replace("\n", " ").replace("|", "/")[:160]
        lines.append(f"| {name} | {labels} | {imp} |")
        out.append({"file": name, **r})
    with open(os.path.join(an.s.demo_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(an.s.demo_dir, "demo_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    log.info("Copiadas %d radiografías de demo a %s", len(out), an.s.demo_dir)
    return out


def write_dataset_card(an: Analyzer, res: dict, demo: list[dict]) -> None:
    s = an.s
    names = {f["key"]: f["name_es"] for f in an.base_cfg["findings"]}
    counts = an.store.counts()

    def table(d):
        return "\n".join(f"| {names.get(k, k)} (`{k}`) | {v} |" for k, v in sorted(d.items(), key=lambda kv: -kv[1]))

    card = f"""# DATASET_CARD — Subconjunto usado por RadioAsist IA

Generado automáticamente por `indexer` el {dt.datetime.now().strftime('%Y-%m-%d %H:%M')}.

## Fuente
- **Dataset (Hugging Face):** [`{s.hf_dataset}`](https://huggingface.co/datasets/{s.hf_dataset})
- **Origen:** Indiana University Chest X-ray Collection, distribuida por OpenI (U.S. National Library of Medicine).
  Radiografías de tórax con informe radiológico en inglés (secciones *findings* e *impression*) y etiquetas MeSH.
- **Licencia:** {LICENSE.get(s.hf_dataset, 'ver ficha del dataset')}. Uso **exclusivamente académico**, sin redistribución
  de imágenes modificadas fuera del proyecto.
- **Datos personales:** el dataset está desidentificado por la fuente. No se usan datos de pacientes reales del consultorio.

## Cómo se obtuvo (sin descargar el dataset completo)
- Lectura en *streaming* de los parquet del repositorio con `HfFileSystem` + `pyarrow`, pidiendo solo las columnas
  necesarias (`uid`, `MeSH`, `Problems`, `findings`, `impression`, `img_frontal`). **No** se descargan las radiografías laterales.
- Solo proyección **frontal**. Imágenes redimensionadas a {INDEX_SIDE} px (índice) y {TEST_SIDE} px (prueba/demo), en escala de grises.
- Se descartan estudios sin indexación (`No Indexing`) o sin texto de informe.
- Etiquetas de RadioAsist derivadas de `Problems`/`MeSH` con los términos de `ai-service/config/findings.yaml` (`dataset_terms`).

## Separación índice / prueba (sin fuga de datos)
- Partición determinista por hash MD5 de `semilla:uid` (semilla {s.seed}). Un estudio está **o** en el índice **o** en prueba.
- Limitación: Open-I no publica identificador de paciente, por lo que no se puede garantizar separación a nivel de paciente.

## Conteos
| Conjunto | Nº de estudios |
|---|---|
| Índice RAG (`rag_cases`, origen dataset) | {res.get('indexed', counts.get('cases'))} |
| Prueba (no indexado, `/data/ai/test_manifest.jsonl`) | {res.get('test', 0)} |
| Descartados al leer | {res.get('skipped', 0)} |
| Demo (`demo_images/`) | {len(demo)} |
| Fragmentos de conocimiento (`rag_knowledge`) | {counts.get('knowledge', 0)} |

### Etiquetas en el índice
| Hallazgo | Casos |
|---|---|
{table(res.get('label_counts_index', {}))}

### Etiquetas en prueba
| Hallazgo | Casos |
|---|---|
{table(res.get('label_counts_test', {}))}

## Uso en disco aproximado
Índice + prueba ≈ {round((res.get('indexed', 0) * 25 + res.get('test', 0) * 45) / 1024, 1)} MB de JPEG en el volumen `images`.
"""
    os.makedirs(s.project_data_dir, exist_ok=True)
    with open(os.path.join(s.project_data_dir, "DATASET_CARD.md"), "w", encoding="utf-8") as f:
        f.write(card)
    an.store.set_meta("dataset", {"name": s.hf_dataset, "license": LICENSE.get(s.hf_dataset), "indexed": res.get("indexed"),
                                  "test": res.get("test"), "label_counts_index": res.get("label_counts_index"),
                                  "label_counts_test": res.get("label_counts_test"),
                                  "updated_at": dt.datetime.now().isoformat(timespec="seconds")})


def main(argv=None):
    ap = argparse.ArgumentParser(description="Indexer de RadioAsist IA")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--knowledge", action="store_true")
    ap.add_argument("--cases", action="store_true")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--reset", action="store_true", help="borra los casos del dataset antes de indexar")
    ap.add_argument("--legacy", action="store_true",
                    help="indexado antiguo (N_INDEX_SAMPLES + N_TEST_SAMPLES) en lugar de la partición formal")
    ap.add_argument("--mode", choices=["stream", "download"], default="stream",
                    help="stream: lectura columnar remota; download: baja un parquet a la vez y lo borra")
    args = ap.parse_args(argv)
    if not (args.all or args.knowledge or args.cases or args.demo):
        args.all = True

    an = Analyzer(get_settings())
    an.load()
    if not an.ready:
        log.error("No se pudieron cargar los modelos: %s", an.load_error)
        sys.exit(1)
    if args.all or args.knowledge:
        log.info("Conocimiento: %s", an.index_knowledge())
    res = {}
    if args.all or args.cases:
        def run_cases(mode, reset):
            if args.legacy:
                return index_cases(an, reset, mode)
            return splits.build(an, iter_rows, map_labels, label_terms(an.base_cfg),
                                LICENSE.get(an.s.hf_dataset, "ver dataset"), mode)
        try:
            res = run_cases(args.mode, args.reset)
        except Exception as e:  # noqa: BLE001
            if args.mode == "stream":
                log.warning("Streaming falló (%s). Reintentando en modo download (un parquet a la vez).", e)
                res = run_cases("download", False)
            else:
                raise
        log.info("Casos: %s", {k: v for k, v in res.items() if not k.startswith("label")})
        stats = an.recompute_zs_stats()
        log.info("Estadísticas zero-shot: %s casos", (stats or {}).get("n"))
    demo = []
    if args.all or args.demo or args.cases:
        demo = pick_demo(an, an.s.n_demo_images)
    if res and "counts" in res:
        splits.write_card(an, res, demo, LICENSE.get(an.s.hf_dataset, "ver dataset"))
    elif res:
        write_dataset_card(an, res, demo)
    log.info("Índice final: %s", an.store.counts())


if __name__ == "__main__":
    main()
