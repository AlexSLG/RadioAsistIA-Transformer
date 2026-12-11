"""Entrena el linear probe sobre BiomedCLIP congelado (make train-probe). 100 % CPU, pocos minutos.

Entrada: embeddings en caché /data/ai/embeddings/{train,val}.npz (los genera el indexer).
Salidas:
  - ai-service/models/probe_v1_linear.pt, probe_v1_mlp.pt y probe_v1.pt (la mejor en validación)
  - reports/tensorboard/<run>/ (curvas por época), reports/learning_curves.png
  - reports/overfitting.png (MLP sin regularización frente a regularizada)
  - reports/data_size_curve.png (10/25/50/100 % del entrenamiento)
  - reports/probe_training.json (hiperparámetros, épocas, métricas de validación, umbrales)

El conjunto de PRUEBA no se usa aquí. Los umbrales por hallazgo se calibran en VALIDACIÓN (máximo F1).

  python scripts/train_probe.py [--config config/probe.yaml] [--skip-extras]
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import os
import random
import shutil
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from torch import nn  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.config import get_settings  # noqa: E402
from app.metrics import auc_macro, calibrate_thresholds, classification_report  # noqa: E402
from app.probe import ProbeHead  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def load_split(emb_dir: str, name: str):
    d = np.load(os.path.join(emb_dir, f"{name}.npz"), allow_pickle=False)
    return d["emb"].astype(np.float32), d["y"].astype(np.float32), [str(k) for k in d["keys"]], [str(u) for u in d["uids"]]


def train_head(arch: str, hp: dict, Xtr, Ytr, Xva, Yva, *, seed: int, batch_size: int, max_epochs: int,
               patience: int | None, pos_weight: torch.Tensor, writer=None) -> tuple[nn.Module, list[dict], int]:
    """Entrena con AdamW + BCE(pos_weight). Early stopping sobre la pérdida de validación si patience."""
    set_seed(seed)
    model = ProbeHead(arch, Ytr.shape[1], hidden=int(hp.get("hidden", 256)), dropout=float(hp.get("dropout", 0.0)))
    opt = torch.optim.AdamW(model.parameters(), lr=float(hp["lr"]), weight_decay=float(hp.get("weight_decay", 0.0)))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    xtr, ytr = torch.from_numpy(Xtr), torch.from_numpy(Ytr)
    xva, yva = torch.from_numpy(Xva), torch.from_numpy(Yva)
    g = torch.Generator().manual_seed(seed)
    hist, best, best_state, best_ep, bad = [], float("inf"), None, 0, 0
    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(len(xtr), generator=g)
        tot = 0.0
        for i in range(0, len(xtr), batch_size):
            b = perm[i:i + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(xtr[b]), ytr[b])
            loss.backward()
            opt.step()
            tot += float(loss) * len(b)
        model.eval()
        with torch.no_grad():
            tr_loss = float(loss_fn(model(xtr), ytr))  # pérdida en modo evaluación (sin dropout)
            lv = model(xva)
            va_loss = float(loss_fn(lv, yva))
            va_auc = auc_macro(Yva, torch.sigmoid(lv).numpy())
        hist.append({"epoch": ep, "train_loss": tr_loss, "val_loss": va_loss, "val_auc_macro": va_auc})
        if writer is not None:
            writer.add_scalar("loss/train", tr_loss, ep)
            writer.add_scalar("loss/val", va_loss, ep)
            writer.add_scalar("auc_macro/val", va_auc, ep)
        if va_loss < best - 1e-5:
            best, best_state, best_ep, bad = va_loss, copy.deepcopy(model.state_dict()), ep, 0
        else:
            bad += 1
            if patience is not None and bad >= patience:
                break
    if patience is not None and best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_ep = len(hist)
    model.eval()
    return model, hist, best_ep


def predict(model: nn.Module, X: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(X))).numpy()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "config", "probe.yaml"))
    ap.add_argument("--skip-extras", action="store_true", help="omite la figura de sobreajuste y la curva de datos")
    args = ap.parse_args(argv)
    s = get_settings()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    seed = int(cfg.get("seed", s.seed))
    torch.set_num_threads(max(1, min(os.cpu_count() or 1, 8)))
    emb_dir = os.path.join(s.ai_data_dir, "embeddings")
    models_dir = os.path.join(ROOT, "models")
    rep = s.reports_dir
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(rep, exist_ok=True)
    t0 = time.time()

    Xtr, Ytr, keys, _ = load_split(emb_dir, "train")
    Xva, Yva, keys_v, _ = load_split(emb_dir, "val")
    assert keys == keys_v, "Las claves de hallazgos no coinciden entre entrenamiento y validación"
    print(f"Entrenamiento {Xtr.shape} · validación {Xva.shape} · hallazgos {keys}")
    mean = Xtr.mean(0) if cfg.get("standardize", True) else np.zeros(Xtr.shape[1], np.float32)
    std = (Xtr.std(0) + 1e-6) if cfg.get("standardize", True) else np.ones(Xtr.shape[1], np.float32)
    Ztr, Zva = (Xtr - mean) / std, (Xva - mean) / std
    pos = Ytr.sum(0)
    pw = torch.tensor(np.clip((len(Ytr) - pos) / np.maximum(pos, 1), 1.0, float(cfg.get("pos_weight_max", 20))),
                      dtype=torch.float32)
    common = dict(seed=seed, batch_size=int(cfg["batch_size"]), max_epochs=int(cfg["max_epochs"]),
                  pos_weight=pw)

    from torch.utils.tensorboard import SummaryWriter
    tb_root = os.path.join(rep, "tensorboard")
    shutil.rmtree(tb_root, ignore_errors=True)

    results, curves = {}, {}
    for arch, hp in cfg["heads"].items():
        w = SummaryWriter(os.path.join(tb_root, f"{cfg['version']}_{arch}"))
        model, hist, best_ep = train_head(arch, hp, Ztr, Ytr, Zva, Yva, patience=int(cfg["patience"]), writer=w, **common)
        w.close()
        pva = predict(model, Zva)
        thr = calibrate_thresholds(Yva.astype(int), pva, keys)
        val = classification_report(Yva.astype(int), pva, keys, thr)
        ckpt = {"version": f"{cfg['version']}_{arch}", "arch": arch, "keys": keys, "state_dict": model.state_dict(),
                "mean": mean.tolist(), "std": std.tolist(), "thresholds": thr,
                "hparams": {**hp, "batch_size": cfg["batch_size"], "max_epochs": cfg["max_epochs"],
                            "patience": cfg["patience"], "pos_weight": [round(float(v), 3) for v in pw],
                            "optimizer": "AdamW", "loss": "BCEWithLogits(pos_weight)", "seed": seed,
                            "standardize": bool(cfg.get("standardize", True))},
                "best_epoch": best_ep, "epochs_run": len(hist), "val_metrics": val,
                "n_train": int(len(Ytr)), "n_val": int(len(Yva)),
                "created": dt.datetime.now().isoformat(timespec="seconds")}
        torch.save(ckpt, os.path.join(models_dir, f"{cfg['version']}_{arch}.pt"))
        results[arch] = {k: ckpt[k] for k in ("version", "hparams", "best_epoch", "epochs_run", "val_metrics", "thresholds")}
        curves[arch] = (hist, best_ep)
        print(f"[{arch}] mejor época {best_ep}/{len(hist)} · val AUC macro {val['auc_macro']} · F1 macro {val['f1_macro']}")

    sel_key = cfg.get("select_by", "val_auc_macro")
    best_arch = max(results, key=lambda a: results[a]["val_metrics"]["auc_macro" if "auc" in sel_key else "f1_macro"])
    shutil.copy(os.path.join(models_dir, f"{cfg['version']}_{best_arch}.pt"), os.path.join(models_dir, f"{cfg['version']}.pt"))
    ck = torch.load(os.path.join(models_dir, f"{cfg['version']}.pt"), weights_only=False)
    ck["version"] = cfg["version"]
    torch.save(ck, os.path.join(models_dir, f"{cfg['version']}.pt"))
    print(f"Seleccionada para {cfg['version']}.pt: {best_arch}")

    # ---- Curvas de aprendizaje (PNG) ----
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for arch, (hist, best_ep) in curves.items():
        ep = [h["epoch"] for h in hist]
        lbl = {"linear": "A · lineal", "mlp": "B · MLP"}.get(arch, arch)
        axes[0].plot(ep, [h["train_loss"] for h in hist], label=lbl)
        axes[1].plot(ep, [h["val_loss"] for h in hist], label=lbl)
        axes[2].plot(ep, [h["val_auc_macro"] for h in hist], label=lbl)
        for ax in axes:
            ax.axvline(best_ep, ls=":", lw=1, color=axes[0].lines[-1].get_color())
    for ax, t in zip(axes, ["Pérdida de entrenamiento", "Pérdida de validación", "AUC macro (validación)"]):
        ax.set_title(t)
        ax.set_xlabel("época")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("Linear probe sobre BiomedCLIP congelado · línea punteada = mejor época (early stopping)")
    fig.tight_layout()
    fig.savefig(os.path.join(rep, "learning_curves.png"), dpi=120)
    plt.close(fig)

    extras = {}
    if not args.skip_extras:
        # ---- Sobreajuste controlado ----
        od = cfg.get("overfit_demo", {})
        arch = od.get("head", "mlp")
        hp = dict(cfg["heads"][arch])
        no_reg = {**hp, "dropout": 0.0, "weight_decay": 0.0}
        c2 = {**common, "max_epochs": int(od.get("epochs", 300))}
        _, h_noreg, _ = train_head(arch, no_reg, Ztr, Ytr, Zva, Yva, patience=None, **c2)
        _, h_reg, be = train_head(arch, hp, Ztr, Ytr, Zva, Yva, patience=None, **c2)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
        for h, lbl, c in [(h_noreg, "sin regularización", "#d62728"), (h_reg, "con dropout + weight decay", "#1f77b4")]:
            ep = [x["epoch"] for x in h]
            axes[0].plot(ep, [x["train_loss"] for x in h], c=c, ls="--", label=f"entrenamiento · {lbl}")
            axes[0].plot(ep, [x["val_loss"] for x in h], c=c, label=f"validación · {lbl}")
            axes[1].plot(ep, [x["val_auc_macro"] for x in h], c=c, label=lbl)
        axes[0].axvline(curves[arch][1], ls=":", c="gray", label="parada temprana (regularizada)")
        axes[0].set_title("Pérdida BCE")
        axes[1].set_title("AUC macro en validación")
        for ax in axes:
            ax.set_xlabel("época")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        fig.suptitle(f"Sobreajuste controlado · cabeza {arch.upper()} {od.get('epochs', 300)} épocas")
        fig.tight_layout()
        fig.savefig(os.path.join(rep, "overfitting.png"), dpi=120)
        plt.close(fig)
        extras["overfit"] = {
            "sin_regularizacion": {"min_val_loss": round(min(x["val_loss"] for x in h_noreg), 4),
                                   "final_val_loss": round(h_noreg[-1]["val_loss"], 4),
                                   "final_train_loss": round(h_noreg[-1]["train_loss"], 4),
                                   "final_val_auc": round(h_noreg[-1]["val_auc_macro"], 4)},
            "con_regularizacion": {"min_val_loss": round(min(x["val_loss"] for x in h_reg), 4),
                                   "final_val_loss": round(h_reg[-1]["val_loss"], 4),
                                   "final_train_loss": round(h_reg[-1]["train_loss"], 4),
                                   "final_val_auc": round(h_reg[-1]["val_auc_macro"], 4)}}

        # ---- Curva de tamaño de datos ----
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(Ztr))
        ds = {a: [] for a in cfg["heads"]}
        fracs = [float(f) for f in cfg.get("data_size_fractions", [0.1, 0.25, 0.5, 1.0])]
        for f in fracs:
            idx = perm[: max(int(len(perm) * f), 32)]
            for a, hp in cfg["heads"].items():
                m, _, _ = train_head(a, hp, Ztr[idx], Ytr[idx], Zva, Yva, patience=int(cfg["patience"]), **common)
                ds[a].append({"fraction": f, "n": int(len(idx)), "val_auc_macro": round(auc_macro(Yva, predict(m, Zva)), 4),
                              "train_auc_macro": round(auc_macro(Ytr[idx], predict(m, Ztr[idx])), 4)})
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for a, pts in ds.items():
            lbl = {"linear": "A · lineal", "mlp": "B · MLP"}.get(a, a)
            l, = ax.plot([p["n"] for p in pts], [p["val_auc_macro"] for p in pts], marker="o", label=f"{lbl} (validación)")
            ax.plot([p["n"] for p in pts], [p["train_auc_macro"] for p in pts], marker=".", ls="--", c=l.get_color(),
                    alpha=0.6, label=f"{lbl} (entrenamiento)")
        ax.set_xscale("log")
        ax.set_xlabel("nº de estudios de entrenamiento")
        ax.set_ylabel("AUC macro")
        ax.set_title("Curva de tamaño de datos")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(rep, "data_size_curve.png"), dpi=120)
        plt.close(fig)
        extras["data_size"] = ds

    summary = {"created": dt.datetime.now().isoformat(timespec="seconds"), "seed": seed, "config": cfg,
               "n_train": int(len(Ytr)), "n_val": int(len(Yva)), "keys": keys, "selected": best_arch,
               "heads": results, **extras, "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(rep, "probe_training.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)
    print(f"Listo en {summary['seconds']} s -> models/{cfg['version']}.pt, reports/learning_curves.png")


if __name__ == "__main__":
    main()
