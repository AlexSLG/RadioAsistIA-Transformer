"""API REST del backend de RadioAsist IA."""
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text

from .config import get_settings
from .db import engine
from .routers import auth_users, clinical, notifications, portal_admin, studies

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
settings = get_settings()

# No arrancar con una clave JWT vacía, de ejemplo o corta: cualquiera podría firmar tokens válidos.
if len(settings.jwt_secret) < 32 or any(w in settings.jwt_secret.lower() for w in ("cambiar", "cambie", "cambia")):
    raise RuntimeError("JWT_SECRET inválido: defina en .env una clave aleatoria de al menos 32 caracteres "
                       "(por ejemplo, la salida de: openssl rand -hex 32).")

app = FastAPI(title="RadioAsist IA — backend", version="0.1.0", docs_url="/api/docs", openapi_url="/api/openapi.json")
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_list, allow_credentials=True,
                   allow_methods=["GET", "POST", "PATCH", "PUT", "DELETE"], allow_headers=["Authorization", "Content-Type"])

for r in (auth_users.router, clinical.router, studies.router, portal_admin.router, notifications.router):
    app.include_router(r)


@app.get("/api/health")
def health():
    with engine.connect() as c:
        c.execute(text("SELECT 1"))
    return {"status": "ok", "service": "backend"}
