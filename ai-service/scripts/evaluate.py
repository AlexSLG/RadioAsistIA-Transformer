"""Evaluación reproducible del prototipo (make eval).

Usa SOLO el conjunto de prueba separado por el indexador (nunca indexado en el RAG) y compara:
  1) Clasificación de hallazgos: zero-shot solo vs zero-shot + votos kNN del RAG
     -> AUC por hallazgo y macro, F1 / precisión / sensibilidad con el umbral "presente", matriz de confusión
        por hallazgo y curvas ROC (PNG).
  2) Informe (en inglés, para comparar con los informes reales de Open-I):
     plantilla sin LLM · LLM sin RAG · LLM con RAG -> BLEU-4, ROUGE-L y BERTScore (F1).
  3) Mapas de calor: IoU = N/A (el subconjunto Open-I usado no trae cajas delimitadoras).
  4) Tiempos por etapa y memoria máxima.

Semillas fijas (SEED). Salidas: reports/metrics.json, reports/metrics.md, reports/roc_*.png, reports/confusion.png

  python scripts/evaluate.py [--n-cls 400] [--n-report 30] [--n-timing 10] [--skip-report]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import re
import resource
import sys
import time

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, roc_curve

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.analyzer import Analyzer, _case_view  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.report.generator import generate_report  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_manifest(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower().replace("xxxx", ""))


def reference_text(rec: dict) -> str:
    return " ".join(x for x in ((rec.get("findings") or "").strip(), (rec.get("impression") or "").strip()) if x)


def report_text(sentences: list[dict]) -> str:
    return " ".join(s["text"] for s in sentences if s.get("section") != "tecnica")


def max_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0  # Linux: KiB


# ------------------------------------------------------------------ clasificación
def eval_classification(an: Analyzer, cfg: dict, recs: list[dict], out_dir: str) -> dict:
    keys = [f["key"] for f in cfg["findings"]]
    names = {f["key"]: f["name_es"] for f in cfg["findings"]}
    thr = {f["key"]: f["threshold_present"] for f in cfg["findings"]}
    k_votes = int(cfg["rag"].get("k_votes", 15))
    y = np.zeros((len(recs), len(keys)), dtype=int)
    p_zs = np.zeros((len(recs), len(keys)))
    p_rag = np.zeros((len(recs), len(keys)))
    t_img, t_rag = [], []
    for i, rec in enumerate(recs):
        y[i] = [1 if k in rec["labels"] else 0 for k in keys]
        pil = Image.open(os.path.join(an.s.images_dir, rec["image_path"]))
        pil.load()
        t0 = time.perf_counter()
        _, _, emb = an.embed_image(pil)
        t_img.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        neigh = an.store.search_cases(emb, k_votes)
        res_rag, _ = an.score(emb, cfg, use_rag=True, neighbors=neigh)
        t_rag.append(time.perf_counter() - t0)
        res_zs, _ = an.score(emb, cfg, use_rag=False)
        p_rag[i] = [r["probability"] for r in res_rag]
        p_zs[i] = [r["probability"] for r in res_zs]
        if (i + 1) % 50 == 0:
            print(f"  clasificación: {i + 1}/{len(recs)}", flush=True)

    modes = {"zero_shot": p_zs, "zero_shot_rag": p_rag}
    per = {}
    for j, k in enumerate(keys):
        row = {"name": names[k], "positives": int(y[:, j].sum()), "threshold": thr[k]}
        for m, p in modes.items():
            pred = (p[:, j] >= thr[k]).astype(int)
            has_both = 0 < y[:, j].sum() < len(y)
            tp = int(((pred == 1) & (y[:, j] == 1)).sum())
            fp = int(((pred == 1) & (y[:, j] == 0)).sum())
            fn = int(((pred == 0) & (y[:, j] == 1)).sum())
            tn = int(((pred == 0) & (y[:, j] == 0)).sum())
            row[m] = {
                "auc": float(roc_auc_score(y[:, j], p[:, j])) if has_both else None,
                "f1": float(f1_score(y[:, j], pred, zero_division=0)),
                "precision": float(precision_score(y[:, j], pred, zero_division=0)),
                "recall": float(recall_score(y[:, j], pred, zero_division=0)),
                "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
            }
        per[k] = row

    def macro(m, metric):
        vals = [per[k][m][metric] for k in keys if per[k][m][metric] is not None and per[k]["positives"] > 0]
        return float(np.mean(vals)) if vals else None

    summary = {m: {"auc_macro": macro(m, "auc"), "f1_macro": macro(m, "f1"),
                   "precision_macro": macro(m, "precision"), "recall_macro": macro(m, "recall")} for m in modes}

    # Curvas ROC
    titles = {"zero_shot": "Zero-shot (BiomedCLIP)", "zero_shot_rag": "Zero-shot + RAG (kNN)"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), sharey=True)
    for ax, (m, p) in zip(axes, modes.items()):
        for j, k in enumerate(keys):
            if 0 < y[:, j].sum() < len(y):
                fpr, tpr, _ = roc_curve(y[:, j], p[:, j])
                ax.plot(fpr, tpr, lw=1.6, label=f"{names[k]} (AUC {per[k][m]['auc']:.2f})")
        ax.plot([0, 1], [0, 1], ls="--", c="#999", lw=1)
        ax.set_title(f"{titles[m]} · AUC macro {summary[m]['auc_macro']:.3f}")
        ax.set_xlabel("1 - especificidad")
        ax.legend(fontsize=7.5, loc="lower right")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Sensibilidad")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "roc_curves.png"), dpi=130)
    plt.close(fig)

    # Matrices de confusión (modo con RAG)
    n = len(keys)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.1 * cols, 2.9 * rows))
    for ax, k in zip(axes.flat, keys):
        c = per[k]["zero_shot_rag"]["confusion"]
        mat = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
        ax.imshow(mat, cmap="Blues")
        for (a, b), v in np.ndenumerate(mat):
            ax.text(b, a, str(v), ha="center", va="center", fontsize=11,
                    color="white" if v > mat.max() * 0.6 else "black")
        ax.set_xticks([0, 1], ["pred. no", "pred. sí"], fontsize=8)
        ax.set_yticks([0, 1], ["real no", "real sí"], fontsize=8)
        ax.set_title(names[k], fontsize=9)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle("Matriz de confusión por hallazgo (zero-shot + RAG, umbral 'presente')", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "confusion.png"), dpi=130)
    plt.close(fig)

    return {"n": len(recs), "per_finding": per, "summary": summary,
            "timings_s": {"embedding_mean": float(np.mean(t_img)), "rag_scoring_mean": float(np.mean(t_rag))}}


# ------------------------------------------------------------------ informes
def eval_reports(an: Analyzer, cfg: dict, recs: list[dict], model_name: str) -> dict:
    from bert_score import score as bert_score
    from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
    from rouge_score import rouge_scorer

    names = {f["key"]: f["name_es"] for f in cfg["findings"]}
    k = int(cfg["rag"].get("k", 5))
    k_votes = int(cfg["rag"].get("k_votes", 15))
    variants = {"plantilla_sin_llm": [], "llm_sin_rag": [], "llm_con_rag": []}
    modes = {v: {"llm": 0, "template": 0} for v in variants}
    t_llm = []
    refs = []
    for i, rec in enumerate(recs):
        refs.append(reference_text(rec))
        pil = Image.open(os.path.join(an.s.images_dir, rec["image_path"]))
        pil.load()
        _, _, emb = an.embed_image(pil)
        neigh = an.store.search_cases(emb, k_votes)
        f_rag, _ = an.score(emb, cfg, use_rag=True, neighbors=neigh)
        f_zs, _ = an.score(emb, cfg, use_rag=False)
        similar = [_case_view(c, names) for c in neigh[:k]]
        detected = [f["finding_id"] for f in f_rag if f["finding_id"] != "normal" and f["status"] in ("presente", "dudoso")]
        knowledge = an.retrieve_knowledge(detected or ["normal"], cfg)

        runs = {
            "plantilla_sin_llm": dict(findings=f_zs, similar=[], knowledge={}, use_llm=False),
            "llm_sin_rag": dict(findings=f_zs, similar=[], knowledge={}, use_llm=True),
            "llm_con_rag": dict(findings=f_rag, similar=similar, knowledge=knowledge, use_llm=True),
        }
        for v, kw in runs.items():
            t0 = time.perf_counter()
            rep = generate_report(kw["findings"], cfg, kw["similar"], kw["knowledge"], an.llm, lang="en",
                                  use_llm=kw["use_llm"], timeout_s=an.s.llm_timeout_s)
            if kw["use_llm"]:
                t_llm.append(time.perf_counter() - t0)
            variants[v].append(report_text(rep["sentences"]))
            modes[v]["llm" if rep["generation_mode"] == "llm" else "template"] += 1
        print(f"  informes: {i + 1}/{len(recs)}", flush=True)

    smooth = SmoothingFunction().method1
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    out = {}
    for v, hyps in variants.items():
        bleu = corpus_bleu([[tokens(r)] for r in refs], [tokens(h) for h in hyps], smoothing_function=smooth)
        rl = float(np.mean([scorer.score(r, h)["rougeL"].fmeasure for r, h in zip(refs, hyps)]))
        _, _, f = bert_score(hyps, refs, model_type=model_name, lang="en", verbose=False, batch_size=8)
        out[v] = {"bleu4": float(bleu), "rougeL": rl, "bertscore_f1": float(f.mean()), "generation_modes": modes[v]}
    out["n"] = len(recs)
    out["llm_time_mean_s"] = float(np.mean(t_llm)) if t_llm else None
    out["examples"] = [{"uid": rec["uid"], "reference": refs[i][:600],
                        **{v: variants[v][i][:600] for v in variants}} for i, rec in enumerate(recs[:3])]
    return out


# ------------------------------------------------------------------ tiempos extremo a extremo
def eval_timings(an: Analyzer, recs: list[dict]) -> dict:
    stages: dict[str, list[int]] = {}
    for rec in recs:
        with open(os.path.join(an.s.images_dir, rec["image_path"]), "rb") as fh:
            res = an.analyze(fh.read(), lang="es", use_rag=True, use_llm=True, with_heatmaps=True)
        for kk, v in res["timings_ms"].items():
            stages.setdefault(kk, []).append(v)
    return {kk: {"mean_ms": float(np.mean(v)), "p95_ms": float(np.percentile(v, 95))} for kk, v in stages.items()}


# ------------------------------------------------------------------ salida
def fmt(x, nd=3):
    return "—" if x is None else f"{x:.{nd}f}"


def write_markdown(m: dict, path: str) -> None:
    c = m["classification"]
    L = ["# Métricas de evaluación — RadioAsist IA", "",
         f"Fecha: {m['date']} · dispositivo: `{m['device']}` · modelo de visión: `{m['vision_model']}` · "
         f"LLM: `{m['llm_model']}` · configuración v{m['config_version']} · semilla {m['seed']}", "",
         "Conjunto de prueba: casos de Open-I (subconjunto de Hugging Face) separados por hash y **nunca indexados** en el RAG.",
         "Prototipo académico: estas cifras no constituyen validación clínica.", "",
         f"## 1. Clasificación de hallazgos (n = {c['n']})", "",
         "| Modo | AUC macro | F1 macro | Precisión macro | Sensibilidad macro |", "|---|---|---|---|---|"]
    for mode, label in (("zero_shot", "Zero-shot (BiomedCLIP)"), ("zero_shot_rag", "Zero-shot + RAG (kNN, fusión)")):
        s = c["summary"][mode]
        L.append(f"| {label} | {fmt(s['auc_macro'])} | {fmt(s['f1_macro'])} | {fmt(s['precision_macro'])} | {fmt(s['recall_macro'])} |")
    L += ["", "Por hallazgo (umbral = 'presente' de la configuración activa):", "",
          "| Hallazgo | Positivos | Umbral | AUC ZS | AUC ZS+RAG | F1 ZS | F1 ZS+RAG | TP/FP/FN/TN (ZS+RAG) |",
          "|---|---|---|---|---|---|---|---|"]
    for k, r in c["per_finding"].items():
        cm = r["zero_shot_rag"]["confusion"]
        L.append(f"| {r['name']} | {r['positives']} | {r['threshold']} | {fmt(r['zero_shot']['auc'])} | {fmt(r['zero_shot_rag']['auc'])} | "
                 f"{fmt(r['zero_shot']['f1'])} | {fmt(r['zero_shot_rag']['f1'])} | {cm['tp']}/{cm['fp']}/{cm['fn']}/{cm['tn']} |")
    L += ["", "Gráficos: `reports/roc_curves.png` y `reports/confusion.png`.", ""]
    r = m.get("reports")
    if r:
        L += [f"## 2. Calidad del informe frente al informe real (n = {r['n']}, en inglés)", "",
              "| Variante | BLEU-4 | ROUGE-L | BERTScore F1 | Informes por LLM / plantilla |", "|---|---|---|---|---|"]
        for v, label in (("plantilla_sin_llm", "Plantilla (sin LLM, sin RAG)"), ("llm_sin_rag", "LLM sin RAG"),
                         ("llm_con_rag", "LLM con RAG (casos + conocimiento)")):
            x = r[v]
            L.append(f"| {label} | {fmt(x['bleu4'])} | {fmt(x['rougeL'])} | {fmt(x['bertscore_f1'])} | "
                     f"{x['generation_modes']['llm']} / {x['generation_modes']['template']} |")
        L += ["", f"BERTScore con `{m['bertscore_model']}`. Tiempo medio del LLM por informe: {fmt(r['llm_time_mean_s'], 1)} s.",
              "Las métricas de texto miden solapamiento con un único informe de referencia; no miden corrección clínica.", ""]
    else:
        L += ["## 2. Calidad del informe", "", "No ejecutada (--skip-report).", ""]
    L += ["## 3. Mapas de calor", "",
          "IoU con cajas de referencia: **N/A**. El subconjunto Open-I usado no incluye cajas delimitadoras; con un conjunto",
          "que las tenga (p. ej. NIH ChestX-ray14 BBox o VinDr-CXR) el script puede extenderse para calcularla.", "",
          f"## 4. Tiempos y memoria (n = {m['timings_n']}, análisis completo con mapas e informe)", "",
          "| Etapa | Media (ms) | p95 (ms) |", "|---|---|---|"]
    for kk, v in m["timings"].items():
        L.append(f"| {kk} | {v['mean_ms']:.0f} | {v['p95_ms']:.0f} |")
    L += ["", f"Embedding de imagen (media): {c['timings_s']['embedding_mean'] * 1000:.0f} ms · "
              f"búsqueda + puntaje RAG (media): {c['timings_s']['rag_scoring_mean'] * 1000:.0f} ms.",
          f"Memoria máxima del proceso de evaluación (RSS): {m['memory']['max_rss_mb']:.0f} MB"
          + (f" · VRAM máxima: {m['memory']['max_vram_mb']:.0f} MB" if m["memory"].get("max_vram_mb") else "") + ".",
          "El LLM se ejecuta en el contenedor de Ollama y su memoria no se incluye aquí.", ""]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-cls", type=int, default=None, help="casos para clasificación (por defecto, todos)")
    ap.add_argument("--n-report", type=int, default=None, help="casos para métricas de informe (EVAL_REPORT_SAMPLES)")
    ap.add_argument("--n-timing", type=int, default=10)
    ap.add_argument("--skip-report", action="store_true")
    args = ap.parse_args(argv)

    s = get_settings()
    seed_all(s.seed)
    out_dir = s.reports_dir
    os.makedirs(out_dir, exist_ok=True)
    manifest = os.path.join(s.ai_data_dir, "test_manifest.jsonl")
    if not os.path.exists(manifest):
        sys.exit("No existe el conjunto de prueba: ejecute primero 'make index'.")
    recs = load_manifest(manifest)
    recs = [r for r in recs if os.path.exists(os.path.join(s.images_dir, r["image_path"]))]
    rng = random.Random(s.seed)
    rng.shuffle(recs)

    an = Analyzer(s)
    an.load()
    cfg = an.config(max_age_s=0)
    if s.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    print(f"Clasificación sobre {len(recs[: args.n_cls or len(recs)])} casos de prueba...", flush=True)
    cls = eval_classification(an, cfg, recs[: args.n_cls or len(recs)], out_dir)

    rep = None
    n_rep = args.n_report or s.eval_report_samples
    if not args.skip_report:
        st = an.llm.status()
        if not st.get("model_available"):
            print("AVISO: el LLM no está disponible; las variantes con LLM caerán a plantilla.", flush=True)
        print(f"Informes sobre {n_rep} casos (3 variantes)...", flush=True)
        rep = eval_reports(an, cfg, recs[:n_rep], s.eval_bertscore_model)

    print(f"Tiempos extremo a extremo sobre {args.n_timing} casos...", flush=True)
    timings = eval_timings(an, recs[: args.n_timing])

    mem = {"max_rss_mb": max_rss_mb()}
    if torch.cuda.is_available() and str(an.device).startswith("cuda"):
        mem["max_vram_mb"] = torch.cuda.max_memory_allocated() / 2**20

    metrics = {
        "date": dt.datetime.now().strftime("%Y-%m-%d %H:%M"), "seed": s.seed, "device": str(an.device),
        "vision_model": s.biomedclip_model, "llm_model": an.llm.model, "config_version": cfg.get("version", 1),
        "bertscore_model": s.eval_bertscore_model, "classification": cls, "reports": rep,
        "heatmap_iou": None, "heatmap_iou_note": "N/A: el subconjunto Open-I no trae cajas delimitadoras",
        "timings": timings, "timings_n": args.n_timing, "memory": mem, "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, ensure_ascii=False, indent=2)
    write_markdown(metrics, os.path.join(out_dir, "metrics.md"))
    print(open(os.path.join(out_dir, "metrics.md"), encoding="utf-8").read())


if __name__ == "__main__":
    main()
