import { Bell, CheckCheck } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api } from "../lib/api";
import { fmtDateTime } from "../lib/format";
import { cx } from "./ui";

interface Notif { id: number; tipo: string; titulo: string; mensaje: string | null; enlace: string | null; leida: boolean; created_at: string }

/** Campana de notificaciones internas (consulta cada 30 s). */
export default function NotificationBell() {
  const [data, setData] = useState<{ items: Notif[]; unread: number }>({ items: [], unread: 0 });
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  const nav = useNavigate();
  const load = useCallback(() => { api<{ items: Notif[]; unread: number }>("/notifications").then(setData).catch(() => undefined); }, []);
  useEffect(() => { load(); const t = window.setInterval(load, 30000); return () => window.clearInterval(t); }, [load]);
  useEffect(() => {
    if (!open) return;
    const h = (e: MouseEvent) => { if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false); };
    document.addEventListener("mousedown", h);
    return () => document.removeEventListener("mousedown", h);
  }, [open]);
  async function go(n: Notif) {
    if (!n.leida) await api(`/notifications/${n.id}/read`, { method: "POST" }).catch(() => undefined);
    setOpen(false);
    load();
    if (n.enlace) nav(n.enlace);
  }
  async function readAll() { await api("/notifications/read-all", { method: "POST" }).catch(() => undefined); load(); }
  return (
    <div className="relative" ref={ref}>
      <button onClick={() => setOpen(!open)} className="relative rounded-lg p-2 text-slate-500 hover:bg-slate-100 hover:text-slate-800"
        aria-label={`Notificaciones${data.unread ? ` (${data.unread} sin leer)` : ""}`} aria-expanded={open}>
        <Bell className="h-5 w-5" />
        {data.unread > 0 && <span className="absolute right-1 top-1 flex h-4 min-w-[16px] items-center justify-center rounded-full bg-red-600 px-1 text-[10px] font-bold text-white">{data.unread > 9 ? "9+" : data.unread}</span>}
      </button>
      {open && (
        <div className="absolute right-0 z-50 mt-2 w-80 overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xl animate-fadein">
          <div className="flex items-center justify-between border-b border-slate-100 px-4 py-2.5">
            <p className="text-sm font-semibold text-slate-800">Notificaciones</p>
            {data.unread > 0 && <button onClick={readAll} className="inline-flex items-center gap-1 text-xs font-medium text-brand-700 hover:underline"><CheckCheck className="h-3.5 w-3.5" />Marcar todas</button>}
          </div>
          <ul className="max-h-96 divide-y divide-slate-100 overflow-y-auto">
            {data.items.length === 0 && <li className="px-4 py-8 text-center text-sm text-slate-500">No tiene notificaciones.</li>}
            {data.items.map((n) => (
              <li key={n.id}>
                <button onClick={() => go(n)} className={cx("w-full px-4 py-3 text-left hover:bg-slate-50", !n.leida && "bg-brand-50/60")}>
                  <p className="flex items-start gap-2 text-sm font-medium text-slate-800">{!n.leida && <span className="mt-1.5 h-2 w-2 shrink-0 rounded-full bg-brand-600" />}{n.titulo}</p>
                  {n.mensaje && <p className="mt-0.5 text-xs leading-snug text-slate-600">{n.mensaje}</p>}
                  <p className="mt-1 text-[11px] text-slate-400">{fmtDateTime(n.created_at)}</p>
                </button>
              </li>))}
          </ul>
        </div>
      )}
    </div>
  );
}
