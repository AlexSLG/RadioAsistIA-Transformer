import { CalendarPlus, ClipboardPlus, FileDown, FileText, HeartPulse, Pencil, ScanLine, Stethoscope, TriangleAlert } from "lucide-react";
import { useState, type FormEvent } from "react";
import { Link, useParams } from "react-router-dom";
import PatientForm from "../components/PatientForm";
import { Alert, Badge, Button, Card, Empty, Field, Modal, PageHeader, Spinner, apptTone, cx, studyTone } from "../components/ui";
import { api, downloadFile } from "../lib/api";
import { useAuth } from "../lib/auth";
import { APPT_LABEL, fmtDate, fmtDateTime, STUDY_LABEL } from "../lib/format";
import { useApi } from "../lib/hooks";
import type { Appointment, Encounter, Patient, Report, Study } from "../lib/types";

type Full = Patient & { citas: Appointment[]; estudios: Study[]; consultas?: Encounter[]; informes?: Report[] };

function EncounterForm({ patientId, onClose, onSaved }: { patientId: number; onClose: () => void; onSaved: () => void }) {
  const [f, setF] = useState({ motivo: "", examen: "", diagnostico: "", indicaciones: "" });
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const set = (k: keyof typeof f) => (e: { target: { value: string } }) => setF({ ...f, [k]: e.target.value });
  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    try { await api("/encounters", { method: "POST", json: { patient_id: patientId, ...f } }); onSaved(); }
    catch (err) { setError((err as Error).message); } finally { setBusy(false); }
  }
  return (
    <Modal open onClose={onClose} title="Registrar consulta" wide
      footer={<><Button variant="secondary" onClick={onClose}>Cancelar</Button><Button form="enc-form" type="submit" loading={busy}>Guardar consulta</Button></>}>
      <form id="enc-form" onSubmit={submit} className="space-y-3">
        <Field label="Motivo de consulta"><input className="input" value={f.motivo} onChange={set("motivo")} required minLength={3} /></Field>
        <Field label="Examen físico"><textarea className="input min-h-[70px]" value={f.examen} onChange={set("examen")} /></Field>
        <Field label="Diagnóstico (texto)"><textarea className="input min-h-[60px]" value={f.diagnostico} onChange={set("diagnostico")} /></Field>
        <Field label="Indicaciones para el paciente" hint="El paciente verá estas indicaciones en su portal."><textarea className="input min-h-[90px]" value={f.indicaciones} onChange={set("indicaciones")} /></Field>
        {error && <Alert>{error}</Alert>}
      </form>
    </Modal>
  );
}

export default function PatientDetail() {
  const { id } = useParams();
  const { user } = useAuth();
  const isDoc = user?.rol === "medico";
  const { data: p, error, loading, reload } = useApi<Full>(`/patients/${id}`);
  const [edit, setEdit] = useState(false);
  const [enc, setEnc] = useState(false);
  const [tab, setTab] = useState(isDoc ? "informes" : "estudios");

  if (loading && !p) return <Spinner />;
  if (error) return <Alert>{error}</Alert>;
  if (!p) return null;

  const tabs = [
    ...(isDoc ? [{ k: "informes", l: `Informes firmados (${p.informes?.length ?? 0})` }, { k: "consultas", l: `Consultas (${p.consultas?.length ?? 0})` }] : []),
    { k: "estudios", l: `Estudios (${p.estudios.length})` }, { k: "citas", l: `Citas (${p.citas.length})` },
  ];

  return (
    <>
      <PageHeader title={p.nombre_completo} subtitle={<>DNI {p.dni} · {p.edad ?? "—"} años · {p.sexo === "F" ? "Femenino" : p.sexo === "M" ? "Masculino" : "—"}</>}
        actions={<>
          <Button variant="secondary" icon={<Pencil className="h-4 w-4" />} onClick={() => setEdit(true)}>Editar datos</Button>
          {isDoc && <Button variant="secondary" icon={<ClipboardPlus className="h-4 w-4" />} onClick={() => setEnc(true)}>Registrar consulta</Button>}
          {isDoc && <Link to="/medico/analisis"><Button icon={<ScanLine className="h-4 w-4" />}>Nuevo análisis</Button></Link>}
          {!isDoc && <Link to={`/asistente/agenda?paciente=${p.id}`}><Button icon={<CalendarPlus className="h-4 w-4" />}>Agendar cita</Button></Link>}
        </>} />
      <div className="grid gap-5 xl:grid-cols-[320px_1fr]">
        <div className="space-y-4">
          <Card title="Datos del paciente">
            <dl className="space-y-2.5 text-sm">
              <div><dt className="text-xs text-slate-500">Fecha de nacimiento</dt><dd>{fmtDate(p.fecha_nacimiento)}</dd></div>
              <div><dt className="text-xs text-slate-500">Teléfono</dt><dd>{p.telefono || "—"}</dd></div>
              <div><dt className="text-xs text-slate-500">Correo</dt><dd>{p.email || "—"}</dd></div>
              <div><dt className="text-xs text-slate-500">Dirección</dt><dd>{p.direccion || "—"}</dd></div>
            </dl>
          </Card>
          <Card title={<span className="flex items-center gap-1.5"><TriangleAlert className="h-4 w-4 text-red-500" />Alergias</span>}>
            <p className={cx("text-sm", p.alergias && !/ningun/i.test(p.alergias) ? "font-medium text-red-700" : "text-slate-600")}>{p.alergias || "No registradas"}</p>
          </Card>
          <Card title={<span className="flex items-center gap-1.5"><HeartPulse className="h-4 w-4 text-brand-700" />Antecedentes</span>}>
            <p className="whitespace-pre-line text-sm text-slate-700">{p.antecedentes || "No registrados"}</p>
          </Card>
        </div>
        <Card padded={false}>
          <div className="flex gap-1 overflow-x-auto border-b border-slate-100 px-3 pt-2" role="tablist">
            {tabs.map((t) => (
              <button key={t.k} role="tab" aria-selected={tab === t.k} onClick={() => setTab(t.k)}
                className={cx("whitespace-nowrap border-b-2 px-3 py-2 text-sm font-medium", tab === t.k ? "border-brand-700 text-brand-800" : "border-transparent text-slate-500 hover:text-slate-700")}>{t.l}</button>
            ))}
          </div>
          <div className="p-4">
            {tab === "informes" && (p.informes?.length ? (
              <ul className="space-y-3">{p.informes.map((r) => (
                <li key={r.id} className="rounded-lg border border-slate-200 p-4">
                  <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                    <p className="flex items-center gap-2 text-sm font-semibold"><FileText className="h-4 w-4 text-brand-700" />Informe de radiografía de tórax</p>
                    <div className="flex items-center gap-2"><Badge tone="green">Firmado {fmtDateTime(r.firmado_en)}</Badge>
                      <Link to={`/medico/analisis/${r.study_id}`} className="text-xs font-medium text-brand-700 hover:underline">Ver con mapas</Link>
                      {r.doctor_id === user?.id && <button type="button" className="inline-flex items-center gap-1 text-xs font-medium text-brand-700 hover:underline"
                        onClick={() => downloadFile(`/reports/${r.id}/pdf`, `informe_${r.id}.pdf`).catch((e) => alert((e as Error).message))}><FileDown className="h-3.5 w-3.5" />PDF</button>}</div>
                  </div>
                  <p className="whitespace-pre-line text-sm text-slate-700">{r.texto_final}</p>
                  <p className="mt-2 text-xs text-slate-500">Firmado por {r.medico}</p>
                </li>))}</ul>
            ) : <Empty icon={<FileText className="h-5 w-5" />} title="Sin informes firmados" />)}
            {tab === "consultas" && (p.consultas?.length ? (
              <ul className="space-y-3">{p.consultas.map((e) => (
                <li key={e.id} className="rounded-lg border border-slate-200 p-4 text-sm">
                  <div className="mb-1 flex justify-between"><p className="flex items-center gap-2 font-semibold"><Stethoscope className="h-4 w-4 text-brand-700" />{e.motivo}</p><span className="text-xs text-slate-500">{fmtDateTime(e.fecha)} · {e.medico}</span></div>
                  {e.examen && <p className="text-slate-600"><span className="font-medium text-slate-700">Examen:</span> {e.examen}</p>}
                  {e.diagnostico && <p className="text-slate-600"><span className="font-medium text-slate-700">Diagnóstico:</span> {e.diagnostico}</p>}
                  {e.indicaciones && <p className="mt-1 rounded-md bg-brand-50 p-2 text-brand-900"><span className="font-medium">Indicaciones:</span> {e.indicaciones}</p>}
                </li>))}</ul>
            ) : <Empty icon={<Stethoscope className="h-5 w-5" />} title="Sin consultas registradas" />)}
            {tab === "estudios" && (p.estudios.length ? (
              <table className="w-full"><thead className="bg-slate-50"><tr><th className="th">Fecha</th><th className="th">Estudio</th><th className="th">Indicación</th><th className="th">Médico</th><th className="th">Estado</th><th className="th" /></tr></thead>
                <tbody className="divide-y divide-slate-100">{p.estudios.map((s) => (
                  <tr key={s.id}><td className="td">{fmtDate(s.created_at)}</td><td className="td">{s.modalidad}</td><td className="td text-slate-600">{s.indicacion || "—"}</td><td className="td">{s.medico}</td>
                    <td className="td"><Badge tone={studyTone(s.estado)}>{STUDY_LABEL[s.estado]}</Badge></td>
                    <td className="td text-right">{isDoc && s.doctor_id === user?.id && <Link className="text-sm font-medium text-brand-700 hover:underline" to={`/medico/analisis/${s.id}`}>{s.estado === "pendiente" ? "Analizar" : "Abrir"}</Link>}</td></tr>))}
                </tbody></table>
            ) : <Empty icon={<ScanLine className="h-5 w-5" />} title="Sin estudios" />)}
            {tab === "citas" && (p.citas.length ? (
              <table className="w-full"><thead className="bg-slate-50"><tr><th className="th">Fecha y hora</th><th className="th">Motivo</th><th className="th">Médico</th><th className="th">Estado</th></tr></thead>
                <tbody className="divide-y divide-slate-100">{p.citas.map((a) => (
                  <tr key={a.id}><td className="td">{fmtDateTime(a.fecha_hora)}</td><td className="td">{a.motivo}</td><td className="td">{a.medico}</td><td className="td"><Badge tone={apptTone(a.estado)}>{APPT_LABEL[a.estado]}</Badge></td></tr>))}
                </tbody></table>
            ) : <Empty title="Sin citas" />)}
          </div>
        </Card>
      </div>
      {edit && <PatientForm open patient={p} onClose={() => setEdit(false)} onSaved={() => { setEdit(false); reload(); }} />}
      {enc && <EncounterForm patientId={p.id} onClose={() => setEnc(false)} onSaved={() => { setEnc(false); setTab("consultas"); reload(); }} />}
    </>
  );
}
