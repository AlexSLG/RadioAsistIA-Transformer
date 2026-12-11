"""Partición formal entrenamiento / validación / prueba de Open-I y caché de embeddings (Sprint 3).

Reglas (semilla fija, sin fuga de datos):
- **Prueba:** los mismos 400 estudios de la línea base. Si existe `data/splits.json` se usan sus uids; si no, se
  reproduce la regla original (hash MD5 de `semilla:uid` < 400/2900, primeros 400 en el orden del streaming).
- **Validación:** ~15 % del resto, estratificado por el hallazgo menos frecuente de cada estudio.
- **Entrenamiento:** todo lo demás. Es también el **índice RAG** (la validación y la prueba nunca se indexan).

Salidas:
- `data/splits.json` (uids por partición + conteos) y `data/DATASET_CARD.md`;
- `/data/ai/{test,val}_manifest.jsonl`;
- `/data/ai/embeddings/{train,val,test}.npz` (embeddings BiomedCLIP congelado, 512-d, normalizados).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import logging
import os
import time

import numpy as np
from PIL import Image

log = logging.getLogger("radioasist.indexer")

LEGACY_TEST_FRAC = 400 / 2900  # regla usada para elegir los 400 estudios de prueba originales
INDEX_SIDE, FULL_SIDE = 384, 512


def _h(seed: int, tag: str, uid: str) -> int:
    return int(hashlib.md5(f"{seed}:{tag}{uid}".encode()).hexdigest(), 16)


def is_legacy_test(uid: str, seed: int) -> bool:
    return _h(seed, "", uid) % 10_000 < LEGACY_TEST_FRAC * 10_000


def splits_path(project_data_dir: str) -> str:
    return os.path.join(project_data_dir, "splits.json")


def load_splits(project_data_dir: str) -> dict | None:
    p = splits_path(project_data_dir)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)
    return None


def stratified_val(rows: list[dict], keys: list[str], seed: int, frac: float) -> set[str]:
    """Elige ~frac de cada estrato (hallazgo más raro del estudio) por orden de hash: determinista."""
    freq = {k: 0 for k in keys}
    for r in rows:
        for l in r["labels"]:
            freq[l] = freq.get(l, 0) + 1

    def stratum(r):
        if not r["labels"]:
            return "_otros"
        return min(r["labels"], key=lambda l: (freq.get(l, 0), l))

    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(stratum(r), []).append(r)
    val = set()
    for g in groups.values():
        g.sort(key=lambda r: _h(seed, "val:", r["uid"]))
        n = int(round(len(g) * frac))
        if len(g) >= 2:
            n = max(n, 1)
        val.update(r["uid"] for r in g[:n])
    return val


def multi_hot(labels: list[list[str]], keys: list[str]) -> np.ndarray:
    y = np.zeros((len(labels), len(keys)), np.int8)
    for i, ls in enumerate(labels):
        for l in ls:
            if l in keys:
                y[i, keys.index(l)] = 1
    return y


def build(an, iter_rows, map_labels, terms, license_str: str, mode: str, val_frac: float = 0.15) -> dict:
    s = an.s
    keys = [f["key"] for f in an.base_cfg["findings"]]
    source = s.hf_dataset
    fixed = load_splits(s.project_data_dir)
    fixed_test = set(fixed["test"]) if fixed else None
    fixed_val = set(fixed["val"]) if fixed else None
    legacy = os.path.join(s.ai_data_dir, "test_manifest.jsonl")
    if fixed_test is None and os.path.exists(legacy):
        with open(legacy, encoding="utf-8") as fh:
            fixed_test = {json.loads(l)["uid"] for l in fh if l.strip()}
        log.info("Prueba fijada a los %d estudios de la línea base (test_manifest.jsonl)", len(fixed_test))
    if fixed:
        log.info("Usando la partición fija de data/splits.json (prueba %d, validación %d)", len(fixed_test), len(fixed_val))

    for d in ("pool", "test", "val", "rag"):
        os.makedirs(os.path.join(s.images_dir, d), exist_ok=True)
    emb_dir = os.path.join(s.ai_data_dir, "embeddings")
    os.makedirs(emb_dir, exist_ok=True)

    # ---- 1) Una pasada por el dataset: estudios frontales válidos -> imagen 512 px + metadatos ----
    rows, skipped, n_test, t0 = [], 0, 0, time.time()
    for row in iter_rows(source, mode):
        uid = str(row.get("uid"))
        img = row.get("img_frontal")
        labels = map_labels(row.get("Problems"), row.get("MeSH"), terms) if img else None
        if labels is None or not ((row.get("findings") or "").strip() or (row.get("impression") or "").strip()):
            skipped += 1
            continue
        if fixed_test is not None:
            split = "test" if uid in fixed_test else None
        else:
            split = "test" if (is_legacy_test(uid, s.seed) and n_test < s.n_test_samples) else None
        n_test += split == "test"
        sub = "test" if split == "test" else "pool"
        rel = f"{sub}/openi_{uid}.jpg"
        path = os.path.join(s.images_dir, rel)
        if not os.path.exists(path):
            im = Image.open(io.BytesIO(img))
            im.load()
            im = im.convert("L")
            im.thumbnail((FULL_SIDE, FULL_SIDE), Image.LANCZOS)
            im.save(path, quality=92)
        rows.append({"uid": uid, "split": split, "image_path": rel, "labels": labels,
                     "findings": row.get("findings") or "", "impression": row.get("impression") or "",
                     "indication": row.get("indication") or "", "problems": row.get("Problems"), "mesh": row.get("MeSH")})
        if len(rows) % 250 == 0:
            log.info("Leídos %d estudios válidos (%d descartados) · %.0fs", len(rows), skipped, time.time() - t0)
    log.info("Estudios frontales válidos: %d · descartados: %d · %.0fs", len(rows), skipped, time.time() - t0)

    # ---- 2) Partición ----
    rest = [r for r in rows if r["split"] != "test"]
    val_uids = fixed_val if fixed_val is not None else stratified_val(rest, keys, s.seed, val_frac)
    for r in rest:
        r["split"] = "val" if r["uid"] in val_uids else "train"
    by = {k: [r for r in rows if r["split"] == k] for k in ("train", "val", "test")}
    log.info("Partición: entrenamiento %d · validación %d · prueba %d",
             len(by["train"]), len(by["val"]), len(by["test"]))

    # Validación en su carpeta (512 px); entrenamiento -> 384 px para el índice RAG.
    for r in by["val"]:
        new = f"val/openi_{r['uid']}.jpg"
        src = os.path.join(s.images_dir, r["image_path"])
        if os.path.exists(src):
            os.replace(src, os.path.join(s.images_dir, new))
        r["image_path"] = new
        old = os.path.join(s.images_dir, f"rag/openi_{r['uid']}.jpg")  # restos del índice anterior
        if os.path.exists(old):
            os.remove(old)
    for r in by["train"]:
        new = f"rag/openi_{r['uid']}.jpg"
        src = os.path.join(s.images_dir, r["image_path"])
        if os.path.exists(src):
            im = Image.open(src)
            im.load()
            im.thumbnail((INDEX_SIDE, INDEX_SIDE), Image.LANCZOS)
            im.save(os.path.join(s.images_dir, new), quality=90)
            os.remove(src)
        r["image_path"] = new

    # ---- 3) Embeddings (encoder congelado) + índice RAG (solo entrenamiento) ----
    log.info("Borrando casos previos del dataset en el índice: %d", an.store.delete_cases(source))
    for split in ("train", "val", "test"):
        part = by[split]
        embs = []
        for i in range(0, len(part), 32):
            batch = part[i:i + 32]
            pils = []
            for r in batch:
                im = Image.open(os.path.join(s.images_dir, r["image_path"]))
                im.load()
                pils.append(im)
            e = an.clip.encode_images(pils)
            embs.append(e)
            if split == "train":
                an.store.upsert_cases([{
                    "source_uid": f"openi_{r['uid']}", "source": source, "license": license_str, "origin": "dataset",
                    "image_path": r["image_path"], "findings_text": r["findings"], "impression": r["impression"],
                    "report_lang": "en", "labels": r["labels"], "raw_labels": r["problems"], "embedding": v,
                } for r, v in zip(batch, e)])
            if (i // 32) % 10 == 0:
                log.info("Embeddings %s: %d/%d · %.0fs", split, min(i + 32, len(part)), len(part), time.time() - t0)
        emb = np.concatenate(embs).astype(np.float32) if embs else np.zeros((0, 512), np.float32)
        np.savez_compressed(os.path.join(emb_dir, f"{split}.npz"), emb=emb, uids=np.array([r["uid"] for r in part]),
                            y=multi_hot([r["labels"] for r in part], keys), keys=np.array(keys))
    for split in ("test", "val"):
        with open(os.path.join(s.ai_data_dir, f"{split}_manifest.jsonl"), "w", encoding="utf-8") as fh:
            for r in by[split]:
                fh.write(json.dumps({k: v for k, v in r.items() if k != "split"}, ensure_ascii=False) + "\n")

    # ---- 4) splits.json ----
    counts = {split: {k: int(sum(k in r["labels"] for r in by[split])) for k in keys} for split in by}
    for split in by:
        counts[split]["_total"] = len(by[split])
    out = {"dataset": source, "seed": s.seed, "created": dt.datetime.now().isoformat(timespec="seconds"),
           "rules": {"test": "mismos 400 estudios de la línea base (hash MD5 semilla:uid)",
                     "val": f"{val_frac:.0%} del resto, estratificado por el hallazgo menos frecuente",
                     "train": "resto; también es el índice RAG"},
           "counts": counts, "skipped": skipped,
           "test": sorted(r["uid"] for r in by["test"]), "val": sorted(r["uid"] for r in by["val"]),
           "train": sorted(r["uid"] for r in by["train"])}
    with open(splits_path(s.project_data_dir), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    return {"indexed": len(by["train"]), "val": len(by["val"]), "test": len(by["test"]), "skipped": skipped,
            "counts": counts, "seconds": round(time.time() - t0, 1)}


def write_card(an, res: dict, demo: list[dict], license_str: str) -> None:
    s = an.s
    names = {f["key"]: f["name_es"] for f in an.base_cfg["findings"]}
    keys = [f["key"] for f in an.base_cfg["findings"]]
    c = res["counts"]
    rows = "\n".join(f"| {names[k]} (`{k}`) | {c['train'][k]} | {c['val'][k]} | {c['test'][k]} | "
                     f"{c['train'][k] + c['val'][k] + c['test'][k]} |" for k in keys)
    tot = {k: c[k]["_total"] for k in c}
    card = f"""# DATASET_CARD — Datos usados por RadioAsist IA

Generado automáticamente por `indexer` el {dt.datetime.now().strftime('%Y-%m-%d %H:%M')}.

## Fuente
- **Dataset (Hugging Face):** [`{s.hf_dataset}`](https://huggingface.co/datasets/{s.hf_dataset})
- **Origen:** Indiana University Chest X-ray Collection, distribuida por OpenI (U.S. National Library of Medicine).
  Radiografías de tórax con informe en inglés (*findings*, *impression*, *indication*) y etiquetas MeSH/Problems.
- **Licencia:** {license_str}. Uso académico; las imágenes no deben redistribuirse modificadas fuera del proyecto.
- **Datos personales:** desidentificado por la fuente. No incluye sexo, edad ni identificador de paciente como campos.

## Cómo se obtuvo (sin descargar el dataset completo)
- Lectura en *streaming* de los parquet con `HfFileSystem` + `pyarrow`, solo con las columnas necesarias
  (sin radiografías laterales). Se usan **todos** los estudios frontales válidos.
- Se descartan estudios sin indexación (`No Indexing`), sin imagen frontal o sin texto de informe.
- Etiquetas de RadioAsist (8 hallazgos, multietiqueta) derivadas de `Problems`/`MeSH` con los términos de
  `ai-service/config/findings.yaml` (`dataset_terms`). Son **etiquetas débiles** (no hay lectura dedicada).

## Partición (semilla {s.seed}, fija en `data/splits.json`)
| Partición | Estudios | Uso |
|---|---|---|
| Entrenamiento | {tot['train']} | entrena el *linear probe* y **es el índice RAG** |
| Validación | {tot['val']} | early stopping, umbrales por hallazgo y pesos del ensamble (~15 %, estratificada) |
| Prueba | {tot['test']} | solo evaluación final (`make eval`); **los mismos 400 de la línea base** |
| Descartados | {res.get('skipped', 0)} | sin indexación, sin imagen frontal o sin texto |

Sin fuga de datos: un estudio pertenece a una sola partición; ni validación ni prueba están en el índice RAG.
Limitación: Open-I no publica identificador de paciente, por lo que la separación es por estudio, no por paciente.

## Hallazgos por partición
| Hallazgo | Entrenamiento | Validación | Prueba | Total |
|---|---|---|---|---|
{rows}

Un estudio puede tener varios hallazgos; los estudios con otras anomalías no cubiertas no tienen ninguna de las 8 etiquetas.

## Otros
- Demo (`demo_images/`): {len(demo)} radiografías del conjunto de **prueba**.
- Fragmentos de conocimiento (`rag_knowledge`): {an.store.counts().get('knowledge', 0)}.
- Embeddings en caché: `/data/ai/embeddings/{{train,val,test}}.npz` (BiomedCLIP congelado, 512-d).
"""
    with open(os.path.join(s.project_data_dir, "DATASET_CARD.md"), "w", encoding="utf-8") as fh:
        fh.write(card)
    an.store.set_meta("dataset", {"name": s.hf_dataset, "license": license_str, "indexed": tot["train"],
                                  "val": tot["val"], "test": tot["test"], "counts": c,
                                  "updated_at": dt.datetime.now().isoformat(timespec="seconds")})
