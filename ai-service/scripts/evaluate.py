"""Evaluación final reproducible (make eval) sobre los MISMOS 400 estudios de prueba de la línea base.

Prueba = data/splits.json["test"] (nunca indexada, nunca usada para entrenar ni para calibrar).
Compara cinco modelos de clasificación, todos con umbrales calibrados en VALIDACIÓN:
  - zero_shot      Modelo base: BiomedCLIP zero-shot (prompts, sin entrenamiento)
  - zero_shot_rag  Base + votos kNN del RAG (índice = entrenamiento)
  - probe_linear   Ajustado A: cabeza lineal (logística) sobre BiomedCLIP congelado
  - probe_mlp      Ajustado B: MLP 512-256-8 con dropout
  - ensemble       Alternativo / final: zero-shot + RAG + linear probe (pesos elegidos en validación)
Para cada uno: AUC/F1/precisión/sensibilidad por hallazgo y macro, IC 95 % bootstrap (1000) de AUC y F1 macro.
Además: ROC comparativas, matriz de confusión del modelo desplegado, análisis de errores con mapas de calor
(reports/errors/), sesgo por sexo (extraído del texto de indicación), E2 del informe (BLEU-4, ROUGE-L, BERTScore),
latencia por etapa y memoria. Semillas fijas.

  python scripts/evaluate.py [--n-report 30] [--n-timing 10] [--skip-report] [--skip-errors] [--n-boot 1000]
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
from sklearn.metrics import roc_curve

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.analyzer import Analyzer, _case_view  # noqa: E402
from app.batch import all_sources, combine, load_npz  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.heatmaps import finding_maps  # noqa: E402
from app.metrics import binarize, bootstrap_ci, classification_report  # noqa: E402
from app.probe import load_probe  # noqa: E402
from app.report.generator import generate_report  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_LABELS = {
    "zero_shot": "Base · zero-shot BiomedCLIP",
    "zero_shot_rag": "Base + RAG (votos kNN)",
    "probe_linear": "Ajustado A · linear probe (lineal)",
    "probe_mlp": "Ajustado B · linear probe (MLP)",
    "ensemble": "Alternativo · ensamble ZS + RAG + probe",
}
COLORS = {"zero_shot": "#7f7f7f", "zero_shot_rag": "#2ca02c", "probe_linear": "#1f77b4", "probe_mlp": "#9467bd",
          "ensemble": "#d62728"}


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


def sex_of(indication: str) -> str:
    t = (indication or "").lower()
    if re.search(r"\b(female|woman|women|girl|lady)\b", t):
        return "F"
    if re.search(r"\b(male|man|men|boy|gentleman)\b", t):
        return "M"
    return "?"


def fmt(x, nd=3):
    return "—" if x is None else f"{x:.{nd}f}"


def ci(x):
    return "—" if not x else f"[{x[0]:.3f}, {x[1]:.3f}]"


# ------------------------------------------------------------------ clasificación
def eval_classification(an: Analyzer, cfg: dict, n_boot: int, out_dir: str) -> tuple[dict, dict, np.ndarray, list[str], list[str]]:
    s = an.s
    Xtr, Ytr, keys, _ = load_npz(s.ai_data_dir, "train")
    Xte, Yte, keys_t, uids = load_npz(s.ai_data_dir, "test")
    assert keys == keys_t
    names = {f["key"]: f["name_es"] for f in cfg["findings"]}
    presets = cfg.get("modes") or {}
    if not presets:
        sys.exit("No hay modos calibrados en model_config: ejecute 'make train-probe'.")
    probes = {a: load_probe(os.path.join(ROOT, "models", f"probe_v1_{a}.pt")) for a in ("linear", "mlp")}
    src = all_sources(an, cfg, Xte, Xtr, Ytr, an.probe)

    preds, thrs = {}, {}
    for m in ("zero_shot", "zero_shot_rag", "ensemble"):
        preds[m] = combine(src, presets[m]["weights"])
        thrs[m] = presets[m]["thresholds"]
    for a, pr in probes.items():
        if pr is not None:
            preds[f"probe_{a}"] = pr.predict_batch(Xte)
            thrs[f"probe_{a}"] = pr.thresholds

    models = {}
    for m, p in preds.items():
        rep = classification_report(Yte, p, keys, thrs[m])
        rep["bootstrap"] = bootstrap_ci(Yte, p, keys, thrs[m], n=n_boot, seed=s.seed)
        rep["label"] = MODEL_LABELS[m]
        if m in presets:
            rep["weights"] = presets[m]["weights"]
            rep["val_auc_macro"] = presets[m].get("val_auc_macro")
        models[m] = rep
        print(f"  {m:14s} AUC {rep['auc_macro']} {rep['bootstrap']['auc_macro_ci95']} · F1 {rep['f1_macro']}", flush=True)

    deployed = (cfg.get("inference") or {}).get("mode", "ensemble")
    best = deployed if deployed in preds else max(models, key=lambda k: models[k]["auc_macro"])

    # ROC comparativas por hallazgo
    fig, axes = plt.subplots(2, 4, figsize=(17, 8.4), sharex=True, sharey=True)
    for ax, (j, k) in zip(axes.flat, enumerate(keys)):
        if 0 < Yte[:, j].sum() < len(Yte):
            for m, p in preds.items():
                fpr, tpr, _ = roc_curve(Yte[:, j], p[:, j])
                ax.plot(fpr, tpr, lw=1.5, c=COLORS[m], label=f"{m} ({models[m]['per_finding'][k]['auc']:.2f})")
        ax.plot([0, 1], [0, 1], ls="--", c="#bbb", lw=1)
        ax.set_title(f"{names[k]} (n+={int(Yte[:, j].sum())})", fontsize=10)
        ax.legend(fontsize=7, loc="lower right")
        ax.grid(alpha=0.25)
    for ax in axes[1]:
        ax.set_xlabel("1 - especificidad")
    for ax in axes[:, 0]:
        ax.set_ylabel("Sensibilidad")
    fig.suptitle(f"Curvas ROC en prueba (n={len(Yte)}) · AUC por modelo entre paréntesis", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "roc_curves.png"), dpi=120)
    plt.close(fig)

    # Barras AUC macro con IC 95 %
    fig, ax = plt.subplots(figsize=(8.5, 4))
    ms = list(models)
    vals = [models[m]["auc_macro"] for m in ms]
    lo = [models[m]["auc_macro"] - models[m]["bootstrap"]["auc_macro_ci95"][0] for m in ms]
    hi = [models[m]["bootstrap"]["auc_macro_ci95"][1] - models[m]["auc_macro"] for m in ms]
    ax.barh(range(len(ms)), vals, xerr=[lo, hi], color=[COLORS[m] for m in ms], capsize=4, alpha=0.85)
    ax.set_yticks(range(len(ms)), [MODEL_LABELS[m] for m in ms], fontsize=9)
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("AUC macro en prueba (IC 95 % bootstrap)")
    for i, v in enumerate(vals):
        ax.text(v + 0.005, i + 0.25, f"{v:.3f}", fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "model_comparison.png"), dpi=120)
    plt.close(fig)

    # Matriz de confusión del modelo desplegado
    yhat = binarize(preds[best], keys, thrs[best])
    fig, axes = plt.subplots(2, 4, figsize=(12.4, 5.8))
    conf = {}
    for ax, (j, k) in zip(axes.flat, enumerate(keys)):
        tp = int(((yhat[:, j] == 1) & (Yte[:, j] == 1)).sum())
        fp = int(((yhat[:, j] == 1) & (Yte[:, j] == 0)).sum())
        fn = int(((yhat[:, j] == 0) & (Yte[:, j] == 1)).sum())
        tn = int(((yhat[:, j] == 0) & (Yte[:, j] == 0)).sum())
        conf[k] = {"tp": tp, "fp": fp, "fn": fn, "tn": tn}
        mat = np.array([[tn, fp], [fn, tp]])
        ax.imshow(mat, cmap="Blues")
        for (a, b), v in np.ndenumerate(mat):
            ax.text(b, a, str(v), ha="center", va="center", fontsize=11, color="white" if v > mat.max() * 0.6 else "black")
        ax.set_xticks([0, 1], ["pred. no", "pred. sí"], fontsize=8)
        ax.set_yticks([0, 1], ["real no", "real sí"], fontsize=8)
        ax.set_title(names[k], fontsize=9)
    fig.suptitle(f"Matriz de confusión por hallazgo · {MODEL_LABELS[best]} (umbral 'presente' de validación)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "confusion.png"), dpi=120)
    plt.close(fig)
    models[best]["confusion"] = conf

    # Sesgo por subgrupo (sexo extraído del texto de indicación; la edad está anonimizada como XXXX)
    recs = {r["uid"]: r for r in load_manifest(os.path.join(s.ai_data_dir, "test_manifest.jsonl"))}
    sex = np.array([sex_of(recs.get(u, {}).get("indication", "")) for u in uids])
    sub = {}
    for g in ("F", "M", "?"):
        idx = np.where(sex == g)[0]
        if len(idx) >= 20:
            r = classification_report(Yte[idx], preds[best][idx], keys, thrs[best])
            sub[g] = {"n": int(len(idx)), "auc_macro": r["auc_macro"], "f1_macro": r["f1_macro"],
                      "recall_macro": r["recall_macro"]}
        else:
            sub[g] = {"n": int(len(idx))}

    out = {"n": int(len(Yte)), "keys": keys, "names": names, "models": models, "deployed": best,
           "subgroups_sex": sub, "n_boot": n_boot}
    return out, preds, Yte, uids, keys


# ------------------------------------------------------------------ análisis de errores
def eval_errors(an: Analyzer, cfg: dict, preds: dict, Y: np.ndarray, uids: list[str], keys: list[str], best: str,
                out_dir: str, per_class: int = 3) -> dict:
    err_dir = os.path.join(out_dir, "errors")
    os.makedirs(err_dir, exist_ok=True)
    for f in os.listdir(err_dir):
        if f.endswith(".png"):
            os.remove(os.path.join(err_dir, f))
    recs = {r["uid"]: r for r in load_manifest(os.path.join(an.s.ai_data_dir, "test_manifest.jsonl"))}
    cfgk = {f["key"]: f for f in cfg["findings"]}
    keys_all, pos, neg = an.prompt_embeddings(cfg)
    thr = (cfg.get("modes") or {}).get(best, {}).get("thresholds") or \
        {f["key"]: {"present": f["threshold_present"]} for f in cfg["findings"]}
    p = preds[best]
    summary = {}
    for j, k in enumerate(keys):
        t = thr[k]["present"]
        fp = [i for i in np.argsort(-p[:, j]) if Y[i, j] == 0 and p[i, j] >= t][:per_class]
        fn = [i for i in np.argsort(p[:, j]) if Y[i, j] == 1 and p[i, j] < t][:per_class]
        cases = [("FP", i) for i in fp] + [("FN", i) for i in fn]
        summary[k] = {"fp": [uids[i] for i in fp], "fn": [uids[i] for i in fn]}
        if not cases:
            continue
        fig, axes = plt.subplots(1, len(cases), figsize=(3.2 * len(cases), 3.9), squeeze=False)
        for ax, (kind, i) in zip(axes[0], cases):
            rec = recs[uids[i]]
            pil = Image.open(os.path.join(an.s.images_dir, rec["image_path"]))
            pil.load()
            gray = np.array(pil.convert("L"))
            ax.imshow(gray, cmap="gray")
            if cfgk[k].get("heatmap", True):
                x, pad = an.clip.prepare(pil)
                ji = keys_all.index(k)
                m = finding_maps(an.clip, x, pad, pos[ji:ji + 1], neg[ji:ji + 1], cfg["heatmap"].get("method", "gradcam"),
                                 float(cfg["heatmap"].get("blur_sigma", 6)), gray=gray,
                                 use_mask=bool(cfg["heatmap"].get("thorax_mask", True)))[0]
                m = np.array(Image.fromarray((m * 255).astype(np.uint8)).resize(gray.shape[::-1]))
                ax.imshow(np.ma.masked_less(m, 60), cmap="jet", alpha=0.45)
            lab = ", ".join(rec["labels"]) or "sin etiqueta"
            ax.set_title(f"{kind} · p={p[i, j]:.2f} (umbral {t:.2f})\nreal: {lab}"[:90], fontsize=7.5,
                         color="#b00" if kind == "FP" else "#06c")
            ax.axis("off")
        fig.suptitle(f"{cfgk[k]['name_es']} — errores de {MODEL_LABELS[best]}", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(err_dir, f"{k}.png"), dpi=100)
        plt.close(fig)
    L = ["# Análisis de errores (conjunto de prueba)", "",
         f"Modelo: {MODEL_LABELS[best]}. Hasta {per_class} falsos positivos (mayor probabilidad entre negativos) y "
         f"{per_class} falsos negativos (menor probabilidad entre positivos) por hallazgo, con su mapa de calor.", "",
         "| Hallazgo | Falsos positivos (uid Open-I) | Falsos negativos (uid Open-I) | Figura |", "|---|---|---|---|"]
    for k, v in summary.items():
        img = f"[{k}.png]({k}.png)" if (v["fp"] or v["fn"]) else "—"
        L.append(f"| {cfgk[k]['name_es']} | {', '.join(v['fp']) or '—'} | {', '.join(v['fn']) or '—'} | {img} |")
    L += ["", "Las etiquetas de referencia son débiles (MeSH/Problems de Open-I): parte de los «errores» pueden ser",
          "discrepancias de etiquetado (p. ej. hallazgos crónicos o mínimos no codificados)."]
    with open(os.path.join(err_dir, "README.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    return summary


# ------------------------------------------------------------------ informes (E2)
def eval_reports(an: Analyzer, cfg: dict, recs: list[dict], emb_by_uid: dict, model_name: str) -> dict:
    from bert_score import score as bert_score
    from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
    from rouge_score import rouge_scorer

    names = {f["key"]: f["name_es"] for f in cfg["findings"]}
    k = int(cfg["rag"].get("k", 5))
    k_votes = int(cfg["rag"].get("k_votes", 15))
    variants = {"plantilla_sin_llm": [], "llm_sin_rag": [], "llm_con_rag": []}
    modes = {v: {"llm": 0, "plantilla": 0} for v in variants}
    t_llm, refs = [], []
    for i, rec in enumerate(recs):
        refs.append(reference_text(rec))
        emb = emb_by_uid[rec["uid"]]
        neigh = an.store.search_cases(emb, max(k, k_votes))
        findings, _ = an.score(emb, cfg, use_rag=True, neighbors=neigh)
        similar = [_case_view(c, names) for c in neigh[:k]]
        detected = [f["finding_id"] for f in findings if f["finding_id"] != "normal" and f["status"] in ("presente", "dudoso")]
        knowledge = an.retrieve_knowledge(detected or ["normal"], cfg)
        runs = {
            "plantilla_sin_llm": dict(similar=[], knowledge={}, use_llm=False),
            "llm_sin_rag": dict(similar=[], knowledge={}, use_llm=True),
            "llm_con_rag": dict(similar=similar, knowledge=knowledge, use_llm=True),
        }
        for v, kw in runs.items():
            t0 = time.perf_counter()
            rep = generate_report(findings, cfg, kw["similar"], kw["knowledge"], an.llm, lang="en",
                                  use_llm=kw["use_llm"], timeout_s=an.s.llm_timeout_s)
            if kw["use_llm"]:
                t_llm.append(time.perf_counter() - t0)
            variants[v].append(report_text(rep["sentences"]))
            modes[v]["llm" if rep["generation_mode"] == "llm" else "plantilla"] += 1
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
    out["examples"] = [{"uid": rec["uid"], "reference": refs[i][:600], **{v: variants[v][i][:600] for v in variants}}
                       for i, rec in enumerate(recs[:3])]
    return out


# ------------------------------------------------------------------ latencia extremo a extremo
def eval_timings(an: Analyzer, recs: list[dict]) -> dict:
    stages: dict[str, list[int]] = {}
    for rec in recs:
        with open(os.path.join(an.s.images_dir, rec["image_path"]), "rb") as fh:
            res = an.analyze(fh.read(), lang="es", use_rag=True, use_llm=True, with_heatmaps=True)
        for kk, v in res["timings_ms"].items():
            stages.setdefault(kk, []).append(v)
        stages.setdefault("_modo_" + res["generation_mode"], []).append(1)
    return {kk: {"mean_ms": float(np.mean(v)), "p95_ms": float(np.percentile(v, 95)), "n": len(v)}
            for kk, v in stages.items()}


# ------------------------------------------------------------------ salida
def write_markdown(m: dict, path: str) -> None:
    c = m["classification"]
    names = c["names"]
    keys = c["keys"]
    M = c["models"]
    order = [k for k in ("zero_shot", "zero_shot_rag", "probe_linear", "probe_mlp", "ensemble") if k in M]
    L = ["# Métricas de evaluación — RadioAsist IA (Sprint 3, versión final)", "",
         f"Fecha: {m['date']} · dispositivo: `{m['device']}` · visión: `{m['vision_model']}` (congelado) · "
         f"LLM: `{m['llm_model']}` · configuración v{m['config_version']} · semilla {m['seed']}", "",
         f"**Conjunto de prueba:** los mismos {c['n']} estudios de Open-I de la línea base (`data/splits.json`), nunca "
         "indexados en el RAG, nunca usados para entrenar ni para elegir umbrales o pesos. Umbrales, pesos del ensamble y "
         "parada temprana se eligieron en **validación**.", "",
         "Prototipo académico: estas cifras no constituyen validación clínica. Las etiquetas de referencia son débiles "
         "(MeSH/Problems de Open-I).", "",
         "## Modelo base frente a ajustado frente a alternativo", "",
         "| Modelo | AUC macro | IC 95 % | F1 macro | IC 95 % | Precisión | Sensibilidad |",
         "|---|---|---|---|---|---|---|"]
    for k in order:
        x = M[k]
        b = x["bootstrap"]
        star = " **(desplegado)**" if k == c["deployed"] else ""
        L.append(f"| {x['label']}{star} | {fmt(x['auc_macro'])} | {ci(b['auc_macro_ci95'])} | {fmt(x['f1_macro'])} | "
                 f"{ci(b['f1_macro_ci95'])} | {fmt(x['precision_macro'])} | {fmt(x['recall_macro'])} |")
    L += ["", f"IC 95 %: bootstrap percentil con {c['n_boot']} réplicas (remuestreo de estudios). "
              "Gráficos: `roc_curves.png`, `model_comparison.png`, `confusion.png`.", ""]
    ens = M.get("ensemble", {}).get("weights")
    if ens:
        L.append(f"Pesos del ensamble (elegidos en validación): zero-shot {ens['w_zero_shot']}, RAG {ens['w_rag']}, "
                 f"probe {ens['w_probe']}. Pesos de Base + RAG: {M['zero_shot_rag']['weights']}.")
        L.append("")
    L += ["### AUC por hallazgo", "", "| Hallazgo | Positivos | " + " | ".join(order) + " |",
          "|---|---|" + "---|" * len(order)]
    for k in keys:
        pos = M[order[0]]["per_finding"][k]["positives"]
        L.append(f"| {names[k]} | {pos} | " + " | ".join(fmt(M[o]['per_finding'][k]['auc']) for o in order) + " |")
    L += ["", "### F1 / precisión / sensibilidad por hallazgo (modelo desplegado, umbral de validación)", "",
          "| Hallazgo | Umbral | F1 | Precisión | Sensibilidad | TP/FP/FN/TN |", "|---|---|---|---|---|---|"]
    d = M[c["deployed"]]
    for k in keys:
        r = d["per_finding"][k]
        cm = d.get("confusion", {}).get(k, {})
        L.append(f"| {names[k]} | {r['threshold']} | {fmt(r['f1'])} | {fmt(r['precision'])} | {fmt(r['recall'])} | "
                 f"{cm.get('tp')}/{cm.get('fp')}/{cm.get('fn')}/{cm.get('tn')} |")
    pt = m.get("probe_training")
    if pt:
        L += ["", "## Linear probe (entrenamiento en CPU)", "",
              f"Entrenamiento n={pt['n_train']}, validación n={pt['n_val']}. Cabeza seleccionada para `probe_v1.pt`: "
              f"**{pt['selected']}** (mayor AUC macro de validación).", "",
              "| Cabeza | Mejor época / ejecutadas | AUC macro val | F1 macro val | Hiperparámetros |", "|---|---|---|---|---|"]
        for a, h in pt["heads"].items():
            hp = h["hparams"]
            desc = f"lr {hp['lr']}, weight decay {hp.get('weight_decay')}" + \
                   (f", oculta {hp.get('hidden')}, dropout {hp.get('dropout')}" if a == "mlp" else "") + \
                   f", lote {hp['batch_size']}, paciencia {hp['patience']}"
            L.append(f"| {a} | {h['best_epoch']} / {h['epochs_run']} | {fmt(h['val_metrics']['auc_macro'])} | "
                     f"{fmt(h['val_metrics']['f1_macro'])} | {desc} |")
        if pt.get("overfit"):
            o = pt["overfit"]
            L += ["", "Sobreajuste controlado (`overfitting.png`, MLP 300 épocas sin parada temprana): sin regularización la "
                      f"pérdida de entrenamiento baja a {o['sin_regularizacion']['final_train_loss']} mientras la de validación "
                      f"sube de {o['sin_regularizacion']['min_val_loss']} (mínimo) a {o['sin_regularizacion']['final_val_loss']}; "
                      f"con dropout + weight decay termina en {o['con_regularizacion']['final_val_loss']} "
                      f"(mínimo {o['con_regularizacion']['min_val_loss']}). Curvas por época: `learning_curves.png` y TensorBoard "
                      "(`reports/tensorboard/`)."]
        if pt.get("data_size"):
            L += ["", "Curva de tamaño de datos (`data_size_curve.png`, AUC macro de validación):", "",
                  "| Fracción | n | " + " | ".join(pt["data_size"]) + " |", "|---|---|" + "---|" * len(pt["data_size"])]
            first = next(iter(pt["data_size"].values()))
            for i, pnt in enumerate(first):
                L.append(f"| {int(pnt['fraction'] * 100)} % | {pnt['n']} | " +
                         " | ".join(fmt(v[i]["val_auc_macro"]) for v in pt["data_size"].values()) + " |")
    sg = c["subgroups_sex"]
    L += ["", "## Sesgo por subgrupo", "",
          "Open-I no publica sexo ni edad como campos. El sexo se extrajo del texto de *indication* (p. ej. «XXXX-year-old "
          "male»); la edad está anonimizada (XXXX), por lo que **no se puede evaluar por edad**.", "",
          "| Subgrupo | n | AUC macro | F1 macro | Sensibilidad macro |", "|---|---|---|---|---|"]
    for g, lbl in (("F", "Mujer"), ("M", "Varón"), ("?", "No consta")):
        x = sg.get(g, {})
        L.append(f"| {lbl} | {x.get('n', 0)} | {fmt(x.get('auc_macro'))} | {fmt(x.get('f1_macro'))} | {fmt(x.get('recall_macro'))} |")
    L += ["", "Diferencias pequeñas con n reducido no son concluyentes (los IC se solapan); se reporta por transparencia.", ""]
    r = m.get("reports")
    if r:
        L += [f"## Calidad del informe frente al informe real (E2, n = {r['n']}, en inglés)", "",
              "Los tres generadores reciben los mismos hallazgos (modo desplegado); cambia la redacción y el contexto.", "",
              "| Variante | BLEU-4 | ROUGE-L | BERTScore F1 | Informes LLM / plantilla |", "|---|---|---|---|---|"]
        for v, label in (("plantilla_sin_llm", "Plantilla (sin LLM, sin RAG)"), ("llm_sin_rag", "LLM sin RAG"),
                         ("llm_con_rag", "LLM con RAG (casos + conocimiento, few-shot)")):
            x = r[v]
            L.append(f"| {label} | {fmt(x['bleu4'])} | {fmt(x['rougeL'])} | {fmt(x['bertscore_f1'])} | "
                     f"{x['generation_modes']['llm']} / {x['generation_modes']['plantilla']} |")
        L += ["", f"BERTScore con `{m['bertscore_model']}`. Tiempo medio del LLM por informe: {fmt(r['llm_time_mean_s'], 1)} s.",
              "Las métricas de texto miden solapamiento con un único informe de referencia; no miden corrección clínica.", ""]
        if m.get("reports_baseline"):
            b = m["reports_baseline"]
            L += [f"Línea base (Sprint 2, prompt anterior): LLM con RAG ROUGE-L {fmt(b.get('rougeL'))}, "
                  f"BERTScore {fmt(b.get('bertscore_f1'))}.", ""]
    else:
        L += ["## Calidad del informe", "", "No ejecutada (--skip-report).", ""]
    iou = m.get("heatmap_iou")
    L += ["## Mapas de calor: IoU y pointing game", ""]
    if iou and iou.get("results"):
        L += [f"NIH ChestX-ray14 BBox ({iou['n_images']} imágenes, {iou['n_boxes']} cajas, streaming). "
              f"Hallazgos evaluables: {', '.join(iou['findings'])}.", "",
              "| Método | IoU media | IoU ≥ 0,1 | Pointing game |", "|---|---|---|---|"]
        for meth, x in iou["results"].items():
            L.append(f"| {meth} | {fmt(x['iou_mean'])} | {fmt(x['iou_ge_0_1'])} | {fmt(x['pointing'])} |")
        L += ["", iou.get("note", ""), ""]
    else:
        L += [(iou or {}).get("note", "No evaluado: Open-I no trae cajas delimitadoras y la evaluación externa con NIH "
              "ChestX-ray14 BBox no se ejecutó (ver `scripts/heatmap_iou.py`)."), ""]
    L += [f"## Latencia por etapa y memoria (n = {m['timings_n']}, análisis completo con mapas e informe LLM)", "",
          "| Etapa | Media (ms) | p95 (ms) |", "|---|---|---|"]
    for kk, v in m["timings"].items():
        if not kk.startswith("_"):
            L.append(f"| {kk} | {v['mean_ms']:.0f} | {v['p95_ms']:.0f} |")
    modes = {kk[6:]: v["n"] for kk, v in m["timings"].items() if kk.startswith("_modo_")}
    L += ["", f"Modo de redacción en estas corridas: {modes}. Inferencia de las 3 fuentes sobre el embedding: "
              f"{m['scoring_ms']:.1f} ms por estudio (lote).",
          f"Memoria máxima del proceso de evaluación (RSS): {m['memory']['max_rss_mb']:.0f} MB"
          + (f" · VRAM máxima: {m['memory']['max_vram_mb']:.0f} MB" if m["memory"].get("max_vram_mb") else "") + ". "
          "El LLM corre en el contenedor de Ollama y su memoria no se incluye.", "",
          "## Análisis de errores", "", "Ver `reports/errors/README.md` (hasta 3 FP y 3 FN por hallazgo con mapa de calor).", ""]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-report", type=int, default=None, help="casos para E2 (EVAL_REPORT_SAMPLES)")
    ap.add_argument("--n-timing", type=int, default=10)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--skip-report", action="store_true")
    ap.add_argument("--skip-errors", action="store_true")
    args = ap.parse_args(argv)

    s = get_settings()
    seed_all(s.seed)
    out_dir = s.reports_dir
    os.makedirs(out_dir, exist_ok=True)
    manifest = os.path.join(s.ai_data_dir, "test_manifest.jsonl")
    if not os.path.exists(manifest) or not os.path.exists(os.path.join(s.ai_data_dir, "embeddings", "test.npz")):
        sys.exit("Falta el conjunto de prueba o la caché de embeddings: ejecute 'make index'.")
    recs = load_manifest(manifest)
    splits = os.path.join(s.project_data_dir, "splits.json")
    if os.path.exists(splits):
        test_uids = set(json.load(open(splits, encoding="utf-8"))["test"])
        assert {r["uid"] for r in recs} == test_uids, "test_manifest.jsonl no coincide con data/splits.json"
    prev = None
    if os.path.exists(os.path.join(out_dir, "metrics.json")):
        try:
            old = json.load(open(os.path.join(out_dir, "metrics.json"), encoding="utf-8"))
            prev = (old.get("reports") or {}).get("llm_con_rag")
            prev = old.get("reports_baseline") or prev
        except Exception:  # noqa: BLE001
            prev = None

    an = Analyzer(s)
    an.load()
    cfg = an.config(max_age_s=0)
    if s.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()

    print(f"Clasificación sobre {len(recs)} estudios de prueba (5 modelos)...", flush=True)
    ts = time.perf_counter()
    cls, preds, Y, uids, keys = eval_classification(an, cfg, args.n_boot, out_dir)
    scoring_ms = (time.perf_counter() - ts) * 1000 / max(len(uids), 1)

    if not args.skip_errors:
        print("Análisis de errores con mapas de calor...", flush=True)
        cls["errors"] = eval_errors(an, cfg, preds, Y, uids, keys, cls["deployed"], out_dir)

    Xte, _, _, te_uids = load_npz(s.ai_data_dir, "test")
    emb_by_uid = dict(zip(te_uids, Xte))
    rng = random.Random(s.seed)
    order = sorted(recs, key=lambda r: r["uid"])
    rng.shuffle(order)
    rep = None
    if not args.skip_report:
        n_rep = args.n_report or s.eval_report_samples
        if not an.llm.status().get("model_available"):
            print("AVISO: el LLM no está disponible; las variantes con LLM caerán a plantilla.", flush=True)
        print(f"E2: informes sobre {n_rep} casos (3 variantes)...", flush=True)
        rep = eval_reports(an, cfg, order[:n_rep], emb_by_uid, s.eval_bertscore_model)

    print(f"Latencia extremo a extremo sobre {args.n_timing} casos...", flush=True)
    timings = eval_timings(an, order[: args.n_timing])
    mem = {"max_rss_mb": max_rss_mb()}
    if torch.cuda.is_available() and str(an.device).startswith("cuda"):
        mem["max_vram_mb"] = torch.cuda.max_memory_allocated() / 2**20

    def _load(name):
        p = os.path.join(out_dir, name)
        return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None

    metrics = {
        "created": dt.datetime.now().isoformat(timespec="seconds"), "date": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "seed": s.seed, "device": str(an.device), "vision_model": s.biomedclip_model, "llm_model": an.llm.model,
        "config_version": cfg.get("version", 1), "bertscore_model": s.eval_bertscore_model,
        "classification": cls, "reports": rep, "reports_baseline": prev,
        "probe_training": _load("probe_training.json"), "heatmap_iou": _load("heatmap_iou.json"),
        "timings": timings, "timings_n": args.n_timing, "scoring_ms": scoring_ms, "memory": mem,
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, ensure_ascii=False, indent=1)
    write_markdown(metrics, os.path.join(out_dir, "metrics.md"))
    print(open(os.path.join(out_dir, "metrics.md"), encoding="utf-8").read())


if __name__ == "__main__":
    main()
