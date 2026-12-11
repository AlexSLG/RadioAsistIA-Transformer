"""Cliente mínimo de Ollama (contenedor del compose, accedido por OLLAMA_BASE_URL)."""
from __future__ import annotations

import json
import logging
import time

import httpx

log = logging.getLogger("radioasist.llm")


class OllamaClient:
    def __init__(self, base_url: str, model: str, timeout_s: float, num_ctx: int = 4096):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        self.num_ctx = num_ctx
        self._status_cache: tuple[float, dict] | None = None

    def status(self, max_age_s: float = 10.0) -> dict:
        now = time.time()
        if self._status_cache and now - self._status_cache[0] < max_age_s:
            return self._status_cache[1]
        st = {"base_url": self.base_url, "model": self.model, "reachable": False, "model_available": False,
              "version": None, "loaded_models": []}
        try:
            with httpx.Client(timeout=3.0) as c:
                st["version"] = c.get(f"{self.base_url}/api/version").json().get("version")
                st["reachable"] = True
                tags = c.get(f"{self.base_url}/api/tags").json().get("models", [])
                names = {m.get("name") for m in tags} | {m.get("model") for m in tags}
                st["installed_models"] = sorted(n for n in names if n)
                st["model_available"] = self.model in names or f"{self.model}:latest" in names
                try:
                    ps = c.get(f"{self.base_url}/api/ps").json().get("models", [])
                    st["loaded_models"] = [m.get("name") for m in ps]
                except Exception:  # noqa: BLE001
                    pass
        except Exception as e:  # noqa: BLE001
            st["error"] = str(e)
        self._status_cache = (now, st)
        return st

    def chat_json(self, system: str, user: str, schema: dict | None, timeout_s: float | None = None,
                  temperature: float = 0.2, num_predict: int = 700, seed: int = 42,
                  examples: list[tuple[str, str]] | None = None) -> dict:
        """Llama a /api/chat pidiendo salida JSON (con esquema si se da). Lanza excepción si falla.
        examples: pares (usuario, asistente) few-shot que se anteponen a la consulta."""
        shots = [m for u, a in (examples or []) for m in ({"role": "user", "content": u}, {"role": "assistant", "content": a})]
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [{"role": "system", "content": system}, *shots, {"role": "user", "content": user}],
            "format": schema if schema else "json",
            "options": {"temperature": temperature, "num_ctx": self.num_ctx, "num_predict": num_predict,
                        "seed": seed},
            "keep_alive": "30m",
        }
        with httpx.Client(timeout=timeout_s or self.timeout_s) as c:
            r = c.post(f"{self.base_url}/api/chat", json=payload)
            r.raise_for_status()
            content = r.json()["message"]["content"]
        return json.loads(content)

    def chat_text(self, system: str, user: str, timeout_s: float | None = None, temperature: float = 0.3,
                  num_predict: int = 500) -> str:
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"temperature": temperature, "num_ctx": self.num_ctx, "num_predict": num_predict,
                        "seed": 42},
            "keep_alive": "30m",
        }
        with httpx.Client(timeout=timeout_s or self.timeout_s) as c:
            r = c.post(f"{self.base_url}/api/chat", json=payload)
            r.raise_for_status()
            return r.json()["message"]["content"].strip()

    def warmup(self) -> None:
        """Carga el modelo en memoria para que el primer informe no pague el arranque en frío."""
        try:
            with httpx.Client(timeout=120) as c:
                c.post(f"{self.base_url}/api/generate", json={"model": self.model, "prompt": "", "keep_alive": "30m"})
            log.info("Modelo LLM %s precargado en Ollama.", self.model)
        except Exception as e:  # noqa: BLE001
            log.warning("No se pudo precargar el LLM (%s); se usará el respaldo de plantillas si hace falta.", e)
