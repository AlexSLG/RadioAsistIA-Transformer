import { CalendarDays, CalendarPlus, CalendarRange, ChevronLeft, ChevronRight, List, X } from "lucide-react";
import { useEffect, useState, type FormEvent, type ReactNode } from "react";
import CalendarView, { Legend, addDays, weekStart } from "../../components/CalendarView";
import { Link, useSearchParams } from "react-router-dom";
import { Alert, Badge, Button, Card, Empty, Field, Modal, PageHeader, Spinner, apptTone, cx } from "../../components/ui";
import { api } from "../../lib/api";
import { useAuth } from "../../lib/auth";
import { APPT_LABEL, fmtDateTime, fmtTime, limaToday, capFirst } from "../../lib/format";
import { useApi } from "../../lib/hooks";
import type { Appointment, Patient } from "../../lib/types";

function NewAppointment({ onClose, onSaved, patientId, date }: { onClose: () => void; onSaved: () => void; patientId?: string; date: string }) {
  const { user } = useAuth();
  const patients = useApi<Patient[]>("/patients");
  const doctors = useApi<{ id: number; nombre: string }[]>("/doctors");
  const [f, setF] = useState({ patient_id: patientId ?? "", doctor_id: user?.rol === "medico" ? String(user.id) : "", fecha: date, hora: "09:00", motivo: "", estado: "programada" });
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  useEffect(() => { if (!f.doctor_id && doctors.data?.length) setF((x) => ({ ...x, doctor_id: String(doctors.data![0].id) })); }, [doctors.data, f.doctor_id]);
  const set = (k: keyof typeof f) => (e: { target: { value: string } }) => setF({ ...f, [k]: e.target.value });
  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await api("/appointments", { method: "POST", json: { patient_id: Number(f.patient_id), doctor_id: Number(f.doctor_id), fecha_hora: `${f.fecha}T${f.hora}:00`, motivo: f.motivo, estado: f.estado } });
      onSaved();
    } catch (err) { setError((err as Error).message); } finally { setBusy(false); }
  }
  return (
    <Modal open onClose={onClose} title="Agendar cita"
      footer={<><Button variant="secondary" onClick={onClose}>Cancelar</Button><Button type="submit" form="appt-form" loading={busy}>Agendar</Button></>}>
      <form id="appt-form" onSubmit={submit} className="grid gap-3 sm:grid-cols-2">
        <Field label="Paciente" className="sm:col-span-2">
          <select className="input" value={f.patient_id} onChange={set("patient_id")} required>
            <option value="">Seleccione...</option>
            {patients.data?.map((p) => <option key={p.id} value={p.id}>{p.apellidos}, {p.nombres} — DNI {p.dni}</option>)}
          </select>
        </Field>
        <Field label="Médico" className="sm:col-span-2">
          <select className="input" value={f.doctor_id} onChange={set("doctor_id")} required disabled={user?.rol === "medico"}>
            {doctors.data?.map((d) => <option key={d.id} value={d.id}>{d.nombre}</option>)}
          </select>
        </Field>
        <Field label="Fecha"><input className="input" type="date" value={f.fecha} min={limaToday()} onChange={set("fecha")} required /></Field>
        <Field label="Hora"><input className="input" type="time" value={f.hora} step={600} onChange={set("hora")} required /></Field>
        <Field label="Motivo" className="sm:col-span-2"><input className="input" value={f.motivo} onChange={set("motivo")} required minLength={3} placeholder="Ej.: control, tos persistente" /></Field>
        <Field label="Estado inicial">
          <select className="input" value={f.estado} onChange={set("estado")}><option value="programada">Programada</option><option value="en_espera">En espera</option></select>
        </Field>
        {error && <div className="sm:col-span-2"><Alert>{error}</Alert></div>}
      </form>
    </Modal>
  );
}

type View = "dia" | "semana" | "lista";
const VIEWS: { k: View; label: string; icon: ReactNode }[] = [
  { k: "semana", label: "Semana", icon: <CalendarRange className="h-4 w-4" /> },
  { k: "dia", label: "Día", icon: <CalendarDays className="h-4 w-4" /> },
  { k: "lista", label: "Lista", icon: <List className="h-4 w-4" /> },
];

export default function Agenda() {
  const { user } = useAuth();
  const [params, setParams] = useSearchParams();
  const [date, setDate] = useState(limaToday());
  const [view, setView] = useState<View>((params.get("vista") as View) || "semana");
  const [open, setOpen] = useState(params.get("nueva") === "1" || !!params.get("paciente"));
  const [sel, setSel] = useState<Appointment | null>(null);
  const monday = weekStart(date);
  const days = view === "semana" ? Array.from({ length: 7 }, (_, i) => addDays(monday, i)) : [date];
  const { data, error, loading, reload } = useApi<Appointment[]>(`/appointments?date=${days[0]}&days=${days.length}`);
  const [err, setErr] = useState<string | null>(null);
  const base = user?.rol === "medico" ? "/medico" : "/asistente";
  const step = view === "semana" ? 7 : 1;
  const shift = (n: number) => setDate(addDays(date, n * step));
  const fmt = (d: string, o: Intl.DateTimeFormatOptions) => new Date(`${d}T12:00:00Z`).toLocaleDateString("es-PE", { ...o, timeZone: "UTC" });
  const label = view === "semana"
    ? `Semana del ${fmt(days[0], { day: "numeric", month: "short" })} al ${fmt(days[6], { day: "numeric", month: "short", year: "numeric" })}`
    : capFirst(fmt(date, { weekday: "long", day: "numeric", month: "long" }));
  const counts = (data ?? []).reduce<Record<string, number>>((m, a) => ({ ...m, [a.estado]: (m[a.estado] ?? 0) + 1 }), {});
  useEffect(() => { if (sel && data) setSel(data.find((a) => a.id === sel.id) ?? null); }, [data]); // eslint-disable-line react-hooks/exhaustive-deps

  async function changeState(a: Appointment, estado: string) {
    setErr(null);
    try { await api(`/appointments/${a.id}`, { method: "PATCH", json: { estado } }); reload(); } catch (e) { setErr((e as Error).message); }
  }
  const changeView = (v: View) => { setView(v); setSel(null); const p = new URLSearchParams(params); p.set("vista", v); setParams(p, { replace: true }); };

  return (
    <>
      <PageHeader title={user?.rol === "medico" ? "Mis citas" : "Agenda de citas"} subtitle="Calendario semanal y diario con colores por estado, o vista de lista."
        actions={<Button icon={<CalendarPlus className="h-4 w-4" />} onClick={() => setOpen(true)}>Agendar cita</Button>} />
      <Card padded={false}>
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 p-3">
          <div className="flex flex-wrap items-center gap-2">
            <button className="rounded-md border border-slate-200 p-1.5 hover:bg-slate-50" onClick={() => shift(-1)} aria-label={view === "semana" ? "Semana anterior" : "Día anterior"}><ChevronLeft className="h-4 w-4" /></button>
            <input type="date" className="input w-auto" value={date} onChange={(e) => e.target.value && setDate(e.target.value)} aria-label="Fecha" />
            <button className="rounded-md border border-slate-200 p-1.5 hover:bg-slate-50" onClick={() => shift(1)} aria-label={view === "semana" ? "Semana siguiente" : "Día siguiente"}><ChevronRight className="h-4 w-4" /></button>
            <span className="ml-1 text-sm font-medium text-slate-700">{label}</span>
            {date !== limaToday() && <Button size="sm" variant="ghost" onClick={() => setDate(limaToday())}>Hoy</Button>}
          </div>
          <div className="inline-flex rounded-lg border border-slate-200 p-0.5" role="tablist" aria-label="Vista de la agenda">
            {VIEWS.map((v) => (
              <button key={v.k} role="tab" aria-selected={view === v.k} onClick={() => changeView(v.k)}
                className={cx("inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-sm font-medium", view === v.k ? "bg-brand-700 text-white" : "text-slate-600 hover:bg-slate-50")}>
                {v.icon}{v.label}
              </button>))}
          </div>
        </div>
        {view !== "lista" && (
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 px-3 py-2">
            <Legend />
            <span className="text-xs text-slate-500">{data?.length ?? 0} citas · {Object.entries(counts).map(([k, v]) => `${v} ${APPT_LABEL[k].toLowerCase()}`).join(" · ") || "sin citas"}</span>
          </div>)}
        {(error || err) && <div className="p-3"><Alert>{error || err}</Alert></div>}
        {loading && !data ? <Spinner /> : view !== "lista" ? (
          <div className={cx("grid", sel && "lg:grid-cols-[1fr_280px]")}>
            <div className="max-h-[70vh] overflow-y-auto">
              <CalendarView days={days} items={data ?? []} onSelect={setSel} selectedId={sel?.id} />
            </div>
            {sel && (
              <aside className="border-t border-slate-100 p-4 lg:border-l lg:border-t-0 animate-fadein" aria-label="Detalle de la cita">
                <div className="mb-2 flex items-start justify-between gap-2">
                  <p className="text-sm font-semibold text-slate-800">{sel.paciente}</p>
                  <button onClick={() => setSel(null)} className="rounded p-0.5 text-slate-400 hover:bg-slate-100" aria-label="Cerrar detalle"><X className="h-4 w-4" /></button>
                </div>
                <dl className="space-y-1.5 text-sm">
                  <div><dt className="text-xs text-slate-500">Fecha y hora</dt><dd>{fmtDateTime(sel.fecha_hora)}</dd></div>
                  <div><dt className="text-xs text-slate-500">Médico</dt><dd>{sel.medico}</dd></div>
                  <div><dt className="text-xs text-slate-500">Motivo</dt><dd>{sel.motivo}</dd></div>
                  <div><dt className="text-xs text-slate-500">Estado</dt><dd className="mt-1">
                    <select className="input py-1.5 text-sm" value={sel.estado} onChange={(e) => changeState(sel, e.target.value)} aria-label="Cambiar estado">
                      {Object.entries(APPT_LABEL).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
                    </select></dd></div>
                </dl>
                <Link className="mt-3 inline-block text-sm font-medium text-brand-700 hover:underline" to={`${base}/pacientes/${sel.patient_id}`}>Ver ficha del paciente</Link>
              </aside>)}
          </div>
        ) : !data?.length ? <Empty title="No hay citas este día">Use «Agendar cita» para registrar una nueva.</Empty> : (
          <div className="overflow-x-auto"><table className="w-full">
            <thead className="bg-slate-50"><tr><th className="th">Hora</th><th className="th">Paciente</th><th className="th">Médico</th><th className="th">Motivo</th><th className="th">Estado</th></tr></thead>
            <tbody className="divide-y divide-slate-100">{data.map((a) => (
              <tr key={a.id} className="hover:bg-slate-50">
                <td className="td font-medium tabular-nums">{fmtTime(a.fecha_hora)}</td>
                <td className="td"><Link className="font-medium text-brand-800 hover:underline" to={`${base}/pacientes/${a.patient_id}`}>{a.paciente}</Link><span className="block text-xs text-slate-500">DNI {a.paciente_dni}</span></td>
                <td className="td">{a.medico}</td>
                <td className="td text-slate-600">{a.motivo}</td>
                <td className="td">
                  <div className="flex items-center gap-2">
                    <Badge tone={apptTone(a.estado)}>{APPT_LABEL[a.estado]}</Badge>
                    <select className="rounded-md border border-slate-200 bg-white px-1.5 py-1 text-xs" value={a.estado} onChange={(e) => changeState(a, e.target.value)} aria-label="Cambiar estado">
                      {Object.entries(APPT_LABEL).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
                    </select>
                  </div>
                </td>
              </tr>))}
            </tbody></table></div>
        )}
      </Card>
      {open && <NewAppointment date={date} patientId={params.get("paciente") ?? undefined}
        onClose={() => { setOpen(false); setParams({ vista: view }); }} onSaved={() => { setOpen(false); setParams({ vista: view }); reload(); }} />}
    </>
  );
}
