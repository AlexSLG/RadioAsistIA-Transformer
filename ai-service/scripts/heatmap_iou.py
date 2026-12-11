"""Validación de los mapas de calor con cajas de radiólogo (NIH ChestX-ray14, BBox_List_2017).

Sin descargar el dataset completo (~45 GB): las imágenes vienen en ZIP en Hugging Face
(alkzar90/NIH-Chest-X-ray-dataset) y un ZIP admite acceso aleatorio, así que se leen solo los índices de cada ZIP y
las imágenes que tienen caja, con peticiones HTTP por rangos. Tiempo máximo configurable (por defecto 45 min);
si se agota se informa lo medido hasta ese momento.

Para cada imagen y hallazgo con caja se calcula, para Grad-CAM y para similitud de parches (patch_sim):
  - IoU entre la caja derivada del mapa (misma regla que la interfaz) y la caja del radiólogo;
  - pointing game: ¿el máximo del mapa cae dentro de la caja del radiólogo?
  - línea base: IoU de una caja centrada fija del 50 % del área (azar informado).
Escribe reports/heatmap_iou.json y reports/heatmap_iou.md.

  python scripts/heatmap_iou.py --per-class 25 --minutes 45
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import random
import sys
import time
import zipfile

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.analyzer import Analyzer  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.heatmaps import bbox_from_map, finding_maps  # noqa: E402
from app.vision import BiomedCLIP  # noqa: E402

REPO = "alkzar90/NIH-Chest-X-ray-dataset"
NIH_TO_KEY = {"Cardiomegaly": "cardiomegalia", "Effusion": "derrame_pleural", "Pneumonia": "consolidacion_neumonia",
              "Pneumothorax": "neumotorax", "Atelectasis": "atelectasia", "Mass": "nodulo_masa", "Nodule": "nodulo_masa"}
REPORTS = os.environ.get("REPORTS_DIR") or get_settings().reports_dir


def iou(a, b) -> float:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def pointing(m: np.ndarray, box) -> bool:
    H, W = m.shape
    y, x = np.unravel_index(int(np.argmax(m)), m.shape)
    return box[0] <= (x + 0.5) / W <= box[2] and box[1] <= (y + 0.5) / H <= box[3]


def load_boxes(fs) -> list[dict]:
    with fs.open(f"datasets/{REPO}/data/BBox_List_2017.csv", "r") as fh:
        rows = list(csv.reader(fh))
    out = []
    for r in rows[1:]:
        if len(r) < 6 or r[1] not in NIH_TO_KEY:
            continue
        x, y, w, h = map(float, r[2:6])
        out.append({"image": r[0], "nih": r[1], "key": NIH_TO_KEY[r[1]], "xywh": [x, y, w, h]})
    return out


def summarize(rows: list[dict]) -> dict:
    res = {}
    keys = sorted({r["key"] for r in rows})
    for method in ("gradcam", "patch_sim"):
        per = {}
        for k in keys + ["_global"]:
            rr = [r for r in rows if k == "_global" or r["key"] == k]
            if not rr:
                continue
            ious = np.array([r[f"iou_{method}"] for r in rr])
            per[k] = {"n": len(rr), "iou_media": round(float(ious.mean()), 4),
                      "iou_mediana": round(float(np.median(ious)), 4),
                      "iou_mayor_0_1": round(float((ious >= 0.1).mean()), 4),
                      "iou_mayor_0_3": round(float((ious >= 0.3).mean()), 4),
                      "pointing_game": round(float(np.mean([r[f"hit_{method}"] for r in rr])), 4)}
        res[method] = per
    rr = rows
    res["caja_centrada_azar"] = {"n": len(rr), "iou_media": round(float(np.mean([r["iou_center"] for r in rr])), 4),
                                 "pointing_game": round(float(np.mean([r["hit_center"] for r in rr])), 4)}
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=25, help="cajas por hallazgo (muestreo con semilla)")
    ap.add_argument("--minutes", type=float, default=45.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    t0 = time.time()
    deadline = t0 + args.minutes * 60
    out_json = os.path.join(REPORTS, "heatmap_iou.json")
    result = {"dataset": f"NIH ChestX-ray14 · BBox_List_2017 ({REPO})", "estado": "no_viable", "motivo": None}
    try:
        from huggingface_hub import HfFileSystem
        fs = HfFileSystem()
        boxes = load_boxes(fs)
        rng = random.Random(args.seed)
        by_key: dict[str, list] = {}
        for b in boxes:
            by_key.setdefault(b["key"], []).append(b)
        sample = []
        for k in sorted(by_key):
            lst = sorted(by_key[k], key=lambda b: (b["image"], b["nih"]))
            rng.shuffle(lst)
            sample += lst[:args.per_class]
        wanted = {b["image"] for b in sample}
        print(f"Cajas NIH utilizables: {len(boxes)} · muestra: {len(sample)} cajas en {len(wanted)} imágenes", flush=True)

        # Índice imagen -> ZIP leyendo solo el directorio central de cada ZIP.
        zips, where = {}, {}
        files = sorted(p for p in fs.ls(f"datasets/{REPO}/data/images", detail=False) if p.endswith(".zip"))
        for p in files:
            fh = fs.open(p, "rb", block_size=1 << 20)
            z = zipfile.ZipFile(fh)
            zips[p] = z
            for name in z.namelist():
                base = os.path.basename(name)
                if base in wanted:
                    where[base] = (p, name)
            if len(where) == len(wanted):
                break
        print(f"Localizadas {len(where)}/{len(wanted)} imágenes en {len(zips)} ZIP · {time.time() - t0:.0f} s", flush=True)

        s = get_settings()
        an = Analyzer(s)
        an.clip = BiomedCLIP(s.biomedclip_model, an.device)
        cfg = an.base_cfg
        keys_all, pos, neg = an.prompt_embeddings(cfg)
        hcfg = cfg.get("heatmap", {})
        thr, sigma = float(hcfg.get("bbox_threshold", 0.55)), float(hcfg.get("blur_sigma", 6))
        use_mask = bool(hcfg.get("thorax_mask", True))

        rows, by_image = [], {}
        for b in sample:
            by_image.setdefault(b["image"], []).append(b)
        for i, (img, bxs) in enumerate(sorted(by_image.items())):
            if time.time() > deadline:
                result["motivo"] = f"tiempo máximo alcanzado ({args.minutes:.0f} min); resultados parciales"
                break
            if img not in where:
                continue
            zp, name = where[img]
            pil = Image.open(io.BytesIO(zips[zp].read(name)))
            pil.load()
            W, H = pil.size
            gray = np.array(pil.convert("L"))
            x, pad = an.clip.prepare(pil)
            ks = sorted({b["key"] for b in bxs})
            idx = [keys_all.index(k) for k in ks]
            maps = {m: dict(zip(ks, finding_maps(an.clip, x, pad, pos[idx], neg[idx], m, sigma, gray=gray,
                                                 use_mask=use_mask)))
                    for m in ("gradcam", "patch_sim")}
            for b in bxs:
                bx, by, bw, bh = b["xywh"]
                gt = [bx / W, by / H, (bx + bw) / W, (by + bh) / H]
                row = {"image": img, "nih": b["nih"], "key": b["key"], "gt": [round(v, 4) for v in gt]}
                for m in ("gradcam", "patch_sim"):
                    mp = maps[m][b["key"]]
                    pred = bbox_from_map(mp, thr) or [0, 0, 0, 0]
                    row[f"iou_{m}"] = round(iou(pred, gt), 4)
                    row[f"hit_{m}"] = bool(pointing(mp, gt))
                center = [0.1464, 0.1464, 0.8536, 0.8536]  # caja centrada con el 50 % del área
                row["iou_center"] = round(iou(center, gt), 4)
                row["hit_center"] = bool(gt[0] <= 0.5 <= gt[2] and gt[1] <= 0.5 <= gt[3])
                rows.append(row)
            if (i + 1) % 10 == 0:
                print(f"  {i + 1}/{len(by_image)} imágenes · {time.time() - t0:.0f} s", flush=True)
        if rows:
            result.update({"estado": "parcial" if result["motivo"] else "completo", "n_cajas": len(rows),
                           "n_imagenes": len({r["image"] for r in rows}), "por_clase_max": args.per_class,
                           "metodo_caja": f"mayor componente del mapa ≥ {thr} × máximo (igual que la interfaz)",
                           "resumen": summarize(rows), "detalle": rows})
        else:
            result["motivo"] = result["motivo"] or "no se pudo leer ninguna imagen"
    except Exception as e:  # noqa: BLE001
        result["motivo"] = f"{type(e).__name__}: {e}"
    result["segundos"] = round(time.time() - t0, 1)
    os.makedirs(REPORTS, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=1)
    write_md(result)
    print(json.dumps({k: v for k, v in result.items() if k != "detalle"}, ensure_ascii=False, indent=1))
    return 0


def write_md(r: dict) -> None:
    L = ["# Validación de mapas de calor con cajas de radiólogo", "",
         f"Dataset: {r['dataset']}. Estado: **{r['estado']}**" + (f" ({r['motivo']})" if r.get("motivo") else "") + ".", ""]
    if r.get("resumen"):
        L += [f"{r['n_cajas']} cajas en {r['n_imagenes']} imágenes (máx. {r['por_clase_max']} por hallazgo, semilla fija). "
              f"Caja del mapa: {r['metodo_caja']}. Pointing game: el máximo del mapa cae dentro de la caja.", "",
              "| Hallazgo | n | IoU Grad-CAM | IoU patch_sim | IoU ≥ 0,1 Grad-CAM | Pointing Grad-CAM | Pointing patch_sim |",
              "|---|---|---|---|---|---|---|"]
        g, p = r["resumen"]["gradcam"], r["resumen"]["patch_sim"]
        for k in sorted(g, key=lambda x: (x == "_global", x)):
            name = "**Global**" if k == "_global" else k
            L.append(f"| {name} | {g[k]['n']} | {g[k]['iou_media']:.3f} | {p[k]['iou_media']:.3f} | "
                     f"{g[k]['iou_mayor_0_1']:.0%} | {g[k]['pointing_game']:.0%} | {p[k]['pointing_game']:.0%} |")
        c = r["resumen"]["caja_centrada_azar"]
        L += ["", f"Línea base (caja centrada fija con 50 % del área): IoU {c['iou_media']:.3f} · pointing {c['pointing_game']:.0%}.",
              "", "Los mapas explican un modelo zero-shot y no son segmentaciones; IoU bajas son esperables. "
              "Las cajas NIH son de otro hospital y otro equipo (cambio de dominio respecto de Open-I)."]
    with open(os.path.join(REPORTS, "heatmap_iou.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    sys.exit(main())
