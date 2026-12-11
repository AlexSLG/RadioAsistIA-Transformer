"""Notificaciones internas (campana de la barra superior). Cada usuario solo ve las suyas."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import Notification, User
from ..schemas import iso
from ..security import get_current_user

router = APIRouter(prefix="/api")


def _out(n: Notification) -> dict:
    return {"id": n.id, "tipo": n.tipo, "titulo": n.titulo, "mensaje": n.mensaje, "enlace": n.enlace,
            "leida": n.leida, "created_at": iso(n.created_at)}


@router.get("/notifications")
def list_notifications(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    items = db.scalars(select(Notification).where(Notification.user_id == user.id)
                       .order_by(Notification.created_at.desc()).limit(30)).all()
    unread = db.scalar(select(func.count()).select_from(Notification)
                       .where(Notification.user_id == user.id, Notification.leida.is_(False))) or 0
    return {"items": [_out(n) for n in items], "unread": unread}


@router.post("/notifications/{nid}/read")
def mark_read(nid: int, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    n = db.get(Notification, nid)
    if not n or n.user_id != user.id:
        raise HTTPException(404, "Notificación no encontrada")
    n.leida = True
    db.commit()
    return _out(n)


@router.post("/notifications/read-all")
def mark_all_read(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    db.execute(update(Notification).where(Notification.user_id == user.id, Notification.leida.is_(False))
               .values(leida=True))
    db.commit()
    return {"ok": True}
