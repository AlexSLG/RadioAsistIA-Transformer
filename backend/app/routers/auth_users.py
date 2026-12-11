"""Autenticación y gestión de usuarios (Administrador)."""
from __future__ import annotations

import secrets
import threading
import time
from collections import defaultdict, deque

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import Patient, User, now
from ..schemas import LoginIn, PasswordReset, UserCreate, UserUpdate, user_out
from ..security import create_token, get_current_user, hash_password, require_roles, verify_password
from ..services import audit

router = APIRouter(prefix="/api")

# Límite simple de intentos fallidos (en memoria, por IP y por correo): protege el login si se publica el sistema.
MAX_FAILS, WINDOW_S = 5, 300
_fails: dict[str, deque] = defaultdict(deque)
_fails_lock = threading.Lock()


def _client_ip(request: Request) -> str:
    return (request.headers.get("x-forwarded-for", "").split(",")[0].strip()
            or (request.client.host if request.client else "?"))


def _blocked(keys: list[str]) -> int:
    """Segundos de espera si alguna clave superó el límite; 0 si puede intentar."""
    now_t = time.monotonic()
    wait = 0
    with _fails_lock:
        for k in keys:
            q = _fails[k]
            while q and now_t - q[0] > WINDOW_S:
                q.popleft()
            if len(q) >= MAX_FAILS:
                wait = max(wait, int(WINDOW_S - (now_t - q[0])) + 1)
    return wait


def _register_fail(keys: list[str]) -> None:
    with _fails_lock:
        for k in keys:
            _fails[k].append(time.monotonic())


@router.post("/auth/login")
def login(body: LoginIn, request: Request, db: Session = Depends(get_db)):
    keys = [f"ip:{_client_ip(request)}", f"email:{body.email.lower()}"]
    wait = _blocked(keys)
    if wait:
        raise HTTPException(429, f"Demasiados intentos fallidos. Espere {max(wait // 60, 1)} minuto(s) e inténtelo de nuevo.",
                            headers={"Retry-After": str(wait)})
    user = db.scalar(select(User).where(User.email == body.email.lower()))
    if not user or not verify_password(body.password, user.password_hash):
        _register_fail(keys)
        audit(db, None, "login_fallido", "user", None, {"email": body.email}, request)
        raise HTTPException(401, "Correo o contraseña incorrectos")
    with _fails_lock:
        _fails.pop(keys[1], None)
    if not user.activo:
        raise HTTPException(403, "Usuario desactivado. Contacte al administrador.")
    token, exp = create_token(user)
    user.last_login = now()
    audit(db, user, "login", "user", user.id, None, request)
    return {"access_token": token, "token_type": "bearer", "expires_in": exp, "user": user_out(user)}


@router.get("/auth/me")
def me(user: User = Depends(get_current_user)):
    return user_out(user)


# ---------------- usuarios (solo Administrador) ----------------
@router.get("/users")
def list_users(db: Session = Depends(get_db), _: User = Depends(require_roles("admin"))):
    return [user_out(u) for u in db.scalars(select(User).order_by(User.rol, User.nombre))]


@router.post("/users", status_code=201)
def create_user(body: UserCreate, request: Request, db: Session = Depends(get_db),
                admin: User = Depends(require_roles("admin"))):
    if db.scalar(select(User).where(User.email == body.email.lower())):
        raise HTTPException(409, "Ya existe un usuario con ese correo")
    if body.rol == "paciente":
        if not body.patient_id or not db.get(Patient, body.patient_id):
            raise HTTPException(422, "Un usuario paciente debe vincularse a una ficha de paciente existente")
    u = User(nombre=body.nombre, email=body.email.lower(), rol=body.rol, password_hash=hash_password(body.password),
             patient_id=body.patient_id if body.rol == "paciente" else None, especialidad=body.especialidad,
             colegiatura=body.colegiatura, activo=True)
    db.add(u)
    db.flush()
    audit(db, admin, "usuario_creado", "user", u.id, {"email": u.email, "rol": u.rol}, request)
    return user_out(u)


@router.patch("/users/{user_id}")
def update_user(user_id: int, body: UserUpdate, request: Request, db: Session = Depends(get_db),
                admin: User = Depends(require_roles("admin"))):
    u = db.get(User, user_id)
    if not u:
        raise HTTPException(404, "Usuario no encontrado")
    data = body.model_dump(exclude_unset=True)
    if u.id == admin.id and (data.get("activo") is False or (data.get("rol") and data["rol"] != "admin")):
        raise HTTPException(422, "No puede desactivar ni quitarse el rol de administrador a sí mismo")
    if data.get("rol", u.rol) == "paciente" and not data.get("patient_id", u.patient_id):
        raise HTTPException(422, "Un usuario paciente debe vincularse a una ficha de paciente")
    for k, v in data.items():
        setattr(u, k, v)
    audit(db, admin, "usuario_editado", "user", u.id, data, request)
    return user_out(u)


@router.post("/users/{user_id}/reset-password")
def reset_password(user_id: int, body: PasswordReset, request: Request, db: Session = Depends(get_db),
                   admin: User = Depends(require_roles("admin"))):
    u = db.get(User, user_id)
    if not u:
        raise HTTPException(404, "Usuario no encontrado")
    temp = body.password or ("Tmp-" + secrets.token_urlsafe(9))
    u.password_hash = hash_password(temp)
    audit(db, admin, "password_restablecida", "user", u.id, None, request)
    return {"ok": True, "temporary_password": None if body.password else temp}


@router.get("/doctors")
def list_doctors(db: Session = Depends(get_db), _: User = Depends(require_roles("medico", "asistente", "admin"))):
    return [{"id": u.id, "nombre": u.nombre, "especialidad": u.especialidad}
            for u in db.scalars(select(User).where(User.rol == "medico", User.activo).order_by(User.nombre))]
