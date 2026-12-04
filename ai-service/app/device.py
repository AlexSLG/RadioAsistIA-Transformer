"""Selección de dispositivo (CPU / CUDA) con caída segura a CPU."""
import logging

import torch

log = logging.getLogger("radioasist.device")


def resolve_device(requested: str) -> dict:
    requested = (requested or "cpu").lower().strip()
    info = {
        "requested": requested,
        "device": "cpu",
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": None,
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
    }
    if requested == "cuda":
        if torch.cuda.is_available():
            info["device"] = "cuda"
            info["gpu_name"] = torch.cuda.get_device_name(0)
            cap = torch.cuda.get_device_capability(0)
            info["gpu_capability"] = f"sm_{cap[0]}{cap[1]}"
            log.info("GPU detectada: %s (%s)", info["gpu_name"], info["gpu_capability"])
        else:
            log.warning("Se pidió DEVICE=cuda pero no hay GPU disponible en el contenedor: se usará CPU.")
    return info
