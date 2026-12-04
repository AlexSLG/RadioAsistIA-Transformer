import { useState, type FormEvent } from "react";
import { api } from "../lib/api";
import type { Patient } from "../lib/types";
import { Alert, Button, Field, Modal } from "./ui";

export default function PatientForm({ open, onClose, onSaved, patient }: { open: boolean; onClose: () => void; onSaved: (p: Patient) => void; patient?: Patient | null }) {
  const [f, setF] = useState(() => ({
    dni: patient?.dni ?? "", nombres: patient?.nombres ?? "", apellidos: patient?.apellidos ?? "",
    fecha_nacimiento: patient?.fecha_nacimiento ?? "", sexo: patient?.sexo ?? "", telefono: patient?.telefono ?? "",
    email: patient?.email ?? "", direccion: patient?.direccion ?? "", alergias: patient?.alergias ?? "", antecedentes: patient?.antecedentes ?? "",
  }));
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const set = (k: keyof typeof f) => (e: { target: { value: string } }) => setF({ ...f, [k]: e.target.value });

  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    const body = Object.fromEntries(Object.entries(f).map(([k, v]) => [k, v === "" ? null : v]));
    try {
      const p = patient
        ? await api<Patient>(`/patients/${patient.id}`, { method: "PATCH", json: body })
        : await api<Patient>("/patients", { method: "POST", json: body });
      onSaved(p);
    } catch (err) { setError((err as Error).message); } finally { setBusy(false); }
  }

  return (
    <Modal open={open} onClose={onClose} title={patient ? "Editar paciente" : "Registrar paciente"} wide
      footer={<><Button variant="secondary" onClick={onClose}>Cancelar</Button><Button type="submit" form="patient-form" loading={busy}>Guardar</Button></>}>
      <form id="patient-form" onSubmit={submit} className="grid gap-3 sm:grid-cols-2">
        <Field label="DNI"><input className="input" value={f.dni} onChange={set("dni")} required minLength={8} maxLength={12} inputMode="numeric" /></Field>
        <Field label="Fecha de nacimiento"><input className="input" type="date" value={f.fecha_nacimiento} onChange={set("fecha_nacimiento")} /></Field>
        <Field label="Nombres"><input className="input" value={f.nombres} onChange={set("nombres")} required /></Field>
        <Field label="Apellidos"><input className="input" value={f.apellidos} onChange={set("apellidos")} required /></Field>
        <Field label="Sexo">
          <select className="input" value={f.sexo} onChange={set("sexo")}><option value="">—</option><option value="F">Femenino</option><option value="M">Masculino</option><option value="X">Otro / no especifica</option></select>
        </Field>
        <Field label="Teléfono"><input className="input" value={f.telefono} onChange={set("telefono")} /></Field>
        <Field label="Correo electrónico"><input className="input" type="email" value={f.email} onChange={set("email")} /></Field>
        <Field label="Dirección"><input className="input" value={f.direccion} onChange={set("direccion")} /></Field>
        <Field label="Alergias" className="sm:col-span-2"><input className="input" value={f.alergias} onChange={set("alergias")} placeholder="Ej.: penicilina, látex" /></Field>
        <Field label="Antecedentes" className="sm:col-span-2"><textarea className="input min-h-[70px]" value={f.antecedentes} onChange={set("antecedentes")} /></Field>
        {error && <div className="sm:col-span-2"><Alert>{error}</Alert></div>}
      </form>
    </Modal>
  );
}
