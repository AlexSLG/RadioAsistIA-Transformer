import { CheckCircle2, UploadCloud } from "lucide-react";
import { useState, type FormEvent } from "react";
import { Alert, Badge, Button, Card, Field, PageHeader, studyTone } from "../../components/ui";
import { api } from "../../lib/api";
import { fmtDateTime, STUDY_LABEL } from "../../lib/format";
import { useApi } from "../../lib/hooks";
import type { Patient, Study } from "../../lib/types";

export default function UploadStudy() {
  const patients = useApi<Patient[]>("/patients");
  const doctors = useApi<{ id: number; nombre: string }[]>("/doctors");
  const recent = useApi<Study[]>("/studies");
  const [f, setF] = useState({ patient_id: "", doctor_id: "", indicacion: "" });
  const [file, setFile] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [ok, setOk] = useState<string | null>(null);

  async function submit(e: FormEvent) {
    e.preventDefault();
    if (!file) return;
    setBusy(true); setError(null); setOk(null);
    try {
      const fd = new FormData();
      fd.append("patient_id", f.patient_id);
      fd.append("doctor_id", f.doctor_id || String(doctors.data?.[0]?.id ?? ""));
      if (f.indicacion) fd.append("indicacion", f.indicacion);
      fd.append("image", file);
      const s = await api<Study>("/studies", { method: "POST", body: fd });
      setOk(`Radiografía cargada para ${s.paciente} y asignada a ${s.medico} como estudio pendiente.`);
      setFile(null); setF({ ...f, indicacion: "" });
      recent.reload();
    } catch (err) { setError((err as Error).message); } finally { setBusy(false); }
  }

  return (
    <>
      <PageHeader title="Cargar radiografía" subtitle="Asigne la radiografía de un paciente a un médico como estudio pendiente de informar." />
      <div className="grid gap-5 lg:grid-cols-2">
        <Card title="Nuevo estudio">
          <form onSubmit={submit} className="space-y-3">
            <Field label="Paciente">
              <select className="input" value={f.patient_id} onChange={(e) => setF({ ...f, patient_id: e.target.value })} required>
                <option value="">Seleccione...</option>
                {patients.data?.map((p) => <option key={p.id} value={p.id}>{p.apellidos}, {p.nombres} — DNI {p.dni}</option>)}
              </select>
            </Field>
            <Field label="Médico asignado">
              <select className="input" value={f.doctor_id} onChange={(e) => setF({ ...f, doctor_id: e.target.value })}>
                {doctors.data?.map((d) => <option key={d.id} value={d.id}>{d.nombre}</option>)}
              </select>
            </Field>
            <Field label="Indicación clínica"><input className="input" value={f.indicacion} onChange={(e) => setF({ ...f, indicacion: e.target.value })} maxLength={300} /></Field>
            <label className="flex cursor-pointer flex-col items-center rounded-xl border-2 border-dashed border-slate-300 bg-slate-50 p-6 text-center hover:border-brand-400">
              <UploadCloud className="mb-2 h-8 w-8 text-slate-400" aria-hidden />
              <span className="text-sm text-slate-600">{file ? file.name : "Seleccione la radiografía (PNG o JPG, máx. 10 MB)"}</span>
              <input type="file" accept="image/png,image/jpeg" className="sr-only" onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
            </label>
            {error && <Alert>{error}</Alert>}
            {ok && <Alert tone="green">{ok}</Alert>}
            <Button type="submit" className="w-full" loading={busy} disabled={!file || !f.patient_id}>Cargar estudio</Button>
          </form>
        </Card>
        <Card title="Estudios recientes" padded={false}>
          <ul className="divide-y divide-slate-100">
            {recent.data?.slice(0, 12).map((s) => (
              <li key={s.id} className="flex items-center justify-between gap-3 px-4 py-3">
                <div className="min-w-0"><p className="truncate text-sm font-medium">{s.paciente}</p><p className="text-xs text-slate-500">{fmtDateTime(s.created_at)} · {s.medico}</p></div>
                <Badge tone={studyTone(s.estado)}>{s.estado === "firmado" ? <CheckCircle2 className="h-3 w-3" /> : null}{STUDY_LABEL[s.estado]}</Badge>
              </li>
            ))}
          </ul>
        </Card>
      </div>
    </>
  );
}
