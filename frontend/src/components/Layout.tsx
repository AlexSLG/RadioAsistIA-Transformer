import { Activity, BrainCircuit, CalendarDays, ChevronRight, ClipboardList, FileHeart, GraduationCap, History, Info, LayoutDashboard, LogOut, Menu, ScanLine, ShieldCheck, Upload, Users, X } from "lucide-react";
import { useState, type ReactNode } from "react";
import { Link, NavLink, Outlet, useLocation } from "react-router-dom";
import NotificationBell from "./NotificationBell";
import { useAuth } from "../lib/auth";
import { ROLE_LABEL } from "../lib/format";
import { cx } from "./ui";

type Item = { to: string; label: string; icon: ReactNode; end?: boolean };
const I = "h-4.5 w-4.5 h-[18px] w-[18px]";

const NAV: Record<string, Item[]> = {
  medico: [
    { to: "/medico", label: "Inicio", icon: <LayoutDashboard className={I} />, end: true },
    { to: "/medico/analisis", label: "Análisis IA", icon: <ScanLine className={I} /> },
    { to: "/medico/pacientes", label: "Pacientes", icon: <Users className={I} /> },
    { to: "/medico/agenda", label: "Mis citas", icon: <CalendarDays className={I} /> },
  ],
  asistente: [
    { to: "/asistente", label: "Inicio", icon: <LayoutDashboard className={I} />, end: true },
    { to: "/asistente/agenda", label: "Agenda de citas", icon: <CalendarDays className={I} /> },
    { to: "/asistente/pacientes", label: "Pacientes", icon: <Users className={I} /> },
    { to: "/asistente/estudios", label: "Cargar radiografía", icon: <Upload className={I} /> },
  ],
  paciente: [
    { to: "/paciente", label: "Mi historia", icon: <FileHeart className={I} />, end: true },
    { to: "/paciente/citas", label: "Mis citas", icon: <CalendarDays className={I} /> },
  ],
  admin: [
    { to: "/admin", label: "Usuarios y roles", icon: <Users className={I} />, end: true },
    { to: "/admin/modelo", label: "Mantenimiento IA", icon: <BrainCircuit className={I} /> },
    { to: "/admin/aprendizaje", label: "Nuevos aprendizajes", icon: <GraduationCap className={I} /> },
    { to: "/admin/auditoria", label: "Auditoría", icon: <History className={I} /> },
  ],
};

const CRUMB: Record<string, string> = {
  medico: "Médico", asistente: "Asistente", paciente: "Paciente", admin: "Administración", analisis: "Análisis IA",
  pacientes: "Pacientes", agenda: "Agenda", estudios: "Estudios", citas: "Citas", modelo: "Mantenimiento IA",
  aprendizaje: "Nuevos aprendizajes", auditoria: "Auditoría", "acerca-del-modelo": "Acerca del modelo",
};

export function Logo({ light }: { light?: boolean }) {
  return (
    <div className="flex items-center gap-2.5">
      <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-brand-600 to-brand-800 shadow-sm">
        <Activity className="h-5 w-5 text-white" aria-hidden />
      </div>
      <div className="leading-tight">
        <p className={cx("text-[15px] font-semibold", light ? "text-white" : "text-slate-900")}>RadioAsist <span className={light ? "text-brand-200" : "text-brand-700"}>IA</span></p>
        <p className={cx("text-[11px]", light ? "text-brand-100/80" : "text-slate-500")}>Apoyo al diagnóstico radiológico</p>
      </div>
    </div>
  );
}

function Breadcrumbs() {
  const { pathname } = useLocation();
  const parts = pathname.split("/").filter(Boolean);
  return (
    <nav aria-label="Ruta de navegación" className="flex items-center gap-1 text-sm text-slate-500">
      {parts.map((p, i) => {
        const to = "/" + parts.slice(0, i + 1).join("/");
        const label = CRUMB[p] ?? (/^\d+$/.test(p) ? `#${p}` : p);
        const last = i === parts.length - 1;
        return (
          <span key={to} className="flex items-center gap-1">
            {i > 0 && <ChevronRight className="h-3.5 w-3.5 text-slate-300" aria-hidden />}
            {last ? <span className="font-medium text-slate-700">{label}</span> : <Link to={to} className="hover:text-brand-700">{label}</Link>}
          </span>
        );
      })}
    </nav>
  );
}

export default function Layout() {
  const { user, logout } = useAuth();
  const [open, setOpen] = useState(false);
  if (!user) return null;
  const items = NAV[user.rol] ?? [];
  const initials = user.nombre.split(" ").filter((w) => /^[A-ZÁÉÍÓÚÑ]/.test(w)).slice(0, 2).map((w) => w[0]).join("");

  const sidebar = (
    <aside className="flex h-full w-64 flex-col bg-gradient-to-b from-brand-900 to-brand-950 px-3 py-4 text-brand-50">
      <div className="px-2 pb-6"><Logo light /></div>
      <nav className="flex-1 space-y-1" aria-label="Menú principal">
        {items.map((it) => (
          <NavLink key={it.to} to={it.to} end={it.end} onClick={() => setOpen(false)}
            className={({ isActive }) => cx("flex items-center gap-3 rounded-lg px-3 py-2 text-sm font-medium transition-colors",
              isActive ? "bg-white/15 text-white shadow-inner" : "text-brand-100/90 hover:bg-white/10 hover:text-white")}>
            {it.icon}{it.label}
          </NavLink>
        ))}
        <div className="my-3 border-t border-white/10" />
        <NavLink to="/acerca-del-modelo" onClick={() => setOpen(false)}
          className={({ isActive }) => cx("flex items-center gap-3 rounded-lg px-3 py-2 text-sm font-medium", isActive ? "bg-white/15 text-white" : "text-brand-100/90 hover:bg-white/10 hover:text-white")}>
          <Info className={I} />Acerca del modelo
        </NavLink>
      </nav>
      <div className="mt-4 rounded-lg bg-white/5 p-3 text-[11px] leading-relaxed text-brand-100/80">
        <ShieldCheck className="mb-1 h-4 w-4" aria-hidden />
        Prototipo académico. El sistema <strong>apoya</strong> al médico y no diagnostica de forma autónoma.
      </div>
    </aside>
  );

  return (
    <div className="flex min-h-screen">
      <div className="sticky top-0 hidden h-screen lg:block">{sidebar}</div>
      {open && (
        <div className="fixed inset-0 z-40 flex lg:hidden">
          <div className="h-full">{sidebar}</div>
          <button className="flex-1 bg-slate-900/40" aria-label="Cerrar menú" onClick={() => setOpen(false)} />
        </div>
      )}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex h-16 items-center justify-between gap-3 border-b border-slate-200 bg-white/90 px-4 backdrop-blur lg:px-8">
          <div className="flex items-center gap-3">
            <button className="rounded-md p-1.5 text-slate-600 hover:bg-slate-100 lg:hidden" onClick={() => setOpen(true)} aria-label="Abrir menú">
              {open ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
            </button>
            <Breadcrumbs />
          </div>
          <div className="flex items-center gap-3">
            <NotificationBell />
            <div className="hidden text-right sm:block">
              <p className="text-sm font-medium text-slate-800">{user.nombre}</p>
              <p className="text-xs text-slate-500">{ROLE_LABEL[user.rol]}</p>
            </div>
            <div className="flex h-9 w-9 items-center justify-center rounded-full bg-brand-100 text-sm font-semibold text-brand-800" aria-hidden>{initials || <ClipboardList className="h-4 w-4" />}</div>
            <button onClick={logout} className="rounded-lg p-2 text-slate-500 hover:bg-slate-100 hover:text-slate-800" aria-label="Cerrar sesión" title="Cerrar sesión">
              <LogOut className="h-5 w-5" />
            </button>
          </div>
        </header>
        <main className="flex-1 px-4 py-6 lg:px-8"><Outlet /></main>
      </div>
    </div>
  );
}
