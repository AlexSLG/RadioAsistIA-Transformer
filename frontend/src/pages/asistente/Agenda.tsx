import { CalendarPlus, ChevronLeft, ChevronRight } from "lucide-react";
import { useEffect, useState, type FormEvent } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { Alert, Badge, Button, Card, Empty, Field, Modal, PageHeader, Spinner, apptTone } from "../../components/ui";
import { api } from "../../lib/api";
import { useAuth } from "../../lib/auth";
import { APPT_LABEL, fmtTime, limaToday, capFirst } from "../../lib/format";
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

export default function Agenda() {
  const { user } = useAuth();
  const [params, setParams] = useSearchParams();
  const [date, setDate] = useState(limaToday());
  const [open, setOpen] = useState(params.get("nueva") === "1" || !!params.get("paciente"));
  const { data, error, loading, reload } = useApi<Appointment[]>(`/appointments?date=${date}`);
  const [err, setErr] = useState<string | null>(null);
  const base = user?.rol === "medico" ? "/medico" : "/asistente";
  const shift = (n: number) => { const d = new Date(`${date}T12:00:00`); d.setDate(d.getDate() + n); setDate(d.toISOString().slice(0, 10)); };
  const label = capFirst(new Date(`${date}T12:00:00`).toLocaleDateString("es-PE", { weekday: "long", day: "numeric", month: "long" }));

  async function changeState(a: Appointment, estado: string) {
    setErr(null);
    try { await api(`/appointments/${a.id}`, { method: "PATCH", json: { estado } }); reload(); } catch (e) { setErr((e as Error).message); }
  }

  return (
    <>
      <PageHeader title={user?.rol === "medico" ? "Mis citas" : "Agenda de citas"} subtitle="Vista de lista por día."
        actions={<Button icon={<CalendarPlus className="h-4 w-4" />} onClick={() => setOpen(true)}>Agendar cita</Button>} />
      <Card padded={false}>
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 p-3">
          <div className="flex items-center gap-2">
            <button className="rounded-md border border-slate-200 p-1.5 hover:bg-slate-50" onClick={() => shift(-1)} aria-label="Día anterior"><ChevronLeft className="h-4 w-4" /></button>
            <input type="date" className="input w-auto" value={date} onChange={(e) => setDate(e.target.value)} aria-label="Fecha" />
            <button className="rounded-md border border-slate-200 p-1.5 hover:bg-slate-50" onClick={() => shift(1)} aria-label="Día siguiente"><ChevronRight className="h-4 w-4" /></button>
            <span className="ml-2 text-sm font-medium text-slate-700">{label}</span>
          </div>
          {date !== limaToday() && <Button size="sm" variant="ghost" onClick={() => setDate(limaToday())}>Hoy</Button>}
        </div>
        {(error || err) && <div className="p-3"><Alert>{error || err}</Alert></div>}
        {loading && !data ? <Spinner /> : !data?.length ? <Empty title="No hay citas este día" /> : (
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
        onClose={() => { setOpen(false); setParams({}); }} onSaved={() => { setOpen(false); setParams({}); reload(); }} />}
    </>
  );
}
