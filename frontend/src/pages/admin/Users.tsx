import { KeyRound, Pencil, UserPlus } from "lucide-react";
import { useState, type FormEvent } from "react";
import { Alert, Badge, Button, Card, Field, Modal, PageHeader, Spinner } from "../../components/ui";
import { api } from "../../lib/api";
import { fmtDateTime, ROLE_LABEL } from "../../lib/format";
import { useApi } from "../../lib/hooks";
import type { Patient, User } from "../../lib/types";

const ROLE_TONE: Record<string, string> = { medico: "brand", asistente: "violet", paciente: "blue", admin: "amber" };

function UserForm({ user, onClose, onSaved }: { user?: User | null; onClose: () => void; onSaved: () => void }) {
  const [f, setF] = useState({ nombre: user?.nombre ?? "", email: user?.email ?? "", rol: user?.rol ?? "medico", password: "", patient_id: user?.patient_id ? String(user.patient_id) : "", especialidad: user?.especialidad ?? "", colegiatura: user?.colegiatura ?? "" });
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const patients = useApi<Patient[]>(f.rol === "paciente" ? "/patients" : null, [f.rol]);
  const set = (k: keyof typeof f) => (e: { target: { value: string } }) => setF({ ...f, [k]: e.target.value });
  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true); setError(null);
    const body: Record<string, unknown> = { nombre: f.nombre, rol: f.rol, patient_id: f.patient_id ? Number(f.patient_id) : null, especialidad: f.especialidad || null, colegiatura: f.colegiatura || null };
    try {
      if (user) await api(`/users/${user.id}`, { method: "PATCH", json: body });
      else await api("/users", { method: "POST", json: { ...body, email: f.email, password: f.password } });
      onSaved();
    } catch (err) { setError((err as Error).message); } finally { setBusy(false); }
  }
  return (
    <Modal open onClose={onClose} title={user ? "Editar usuario" : "Crear usuario"}
      footer={<><Button variant="secondary" onClick={onClose}>Cancelar</Button><Button form="user-form" type="submit" loading={busy}>Guardar</Button></>}>
      <form id="user-form" onSubmit={submit} className="space-y-3">
        <Field label="Nombre completo"><input className="input" value={f.nombre} onChange={set("nombre")} required minLength={3} /></Field>
        <Field label="Correo"><input className="input" type="email" value={f.email} onChange={set("email")} required disabled={!!user} /></Field>
        <Field label="Rol">
          <select className="input" value={f.rol} onChange={set("rol")}>{Object.entries(ROLE_LABEL).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select>
        </Field>
        {f.rol === "paciente" && (
          <Field label="Ficha de paciente vinculada" hint="El paciente solo podrá ver los datos de esta ficha.">
            <select className="input" value={f.patient_id} onChange={set("patient_id")} required>
              <option value="">Seleccione...</option>{patients.data?.map((p) => <option key={p.id} value={p.id}>{p.apellidos}, {p.nombres} — DNI {p.dni}</option>)}
            </select>
          </Field>
        )}
        {f.rol === "medico" && (
          <div className="grid gap-3 sm:grid-cols-2">
            <Field label="Especialidad"><input className="input" value={f.especialidad} onChange={set("especialidad")} /></Field>
            <Field label="Colegiatura (CMP)"><input className="input" value={f.colegiatura} onChange={set("colegiatura")} /></Field>
          </div>
        )}
        {!user && <Field label="Contraseña inicial" hint="Mínimo 8 caracteres."><input className="input" type="password" value={f.password} onChange={set("password")} required minLength={8} autoComplete="new-password" /></Field>}
        {error && <Alert>{error}</Alert>}
      </form>
    </Modal>
  );
}

export default function UsersPage() {
  const { data, error, loading, reload } = useApi<User[]>("/users");
  const [editing, setEditing] = useState<User | null | undefined>(undefined);
  const [msg, setMsg] = useState<{ tone: "green" | "red"; text: string } | null>(null);
  async function toggle(u: User) {
    try { await api(`/users/${u.id}`, { method: "PATCH", json: { activo: !u.activo } }); reload(); }
    catch (e) { setMsg({ tone: "red", text: (e as Error).message }); }
  }
  async function reset(u: User) {
    if (!confirm(`¿Restablecer la contraseña de ${u.nombre}? Se generará una contraseña temporal.`)) return;
    try { const r = await api<{ temporary_password: string }>(`/users/${u.id}/reset-password`, { method: "POST", json: {} }); setMsg({ tone: "green", text: `Contraseña temporal de ${u.email}: ${r.temporary_password} (compártala por un canal seguro).` }); }
    catch (e) { setMsg({ tone: "red", text: (e as Error).message }); }
  }
  return (
    <>
      <PageHeader title="Usuarios y roles" subtitle="Cree, edite, active o desactive cuentas y asigne roles."
        actions={<Button icon={<UserPlus className="h-4 w-4" />} onClick={() => setEditing(null)}>Crear usuario</Button>} />
      {msg && <div className="mb-4"><Alert tone={msg.tone}>{msg.text}</Alert></div>}
      {error && <Alert>{error}</Alert>}
      <Card padded={false}>
        {loading && !data ? <Spinner /> : (
          <div className="overflow-x-auto"><table className="w-full">
            <thead className="bg-slate-50"><tr><th className="th">Usuario</th><th className="th">Rol</th><th className="th">Estado</th><th className="th hidden xl:table-cell">Último acceso</th><th className="th text-right">Acciones</th></tr></thead>
            <tbody className="divide-y divide-slate-100">{data?.map((u) => (
              <tr key={u.id} className={u.activo ? "" : "opacity-60"}>
                <td className="td"><p className="font-medium text-slate-800">{u.nombre}</p><p className="text-xs text-slate-500">{u.email}</p></td>
                <td className="td"><Badge tone={ROLE_TONE[u.rol]}>{ROLE_LABEL[u.rol]}</Badge></td>
                <td className="td"><Badge tone={u.activo ? "green" : "slate"}>{u.activo ? "Activo" : "Inactivo"}</Badge></td>
                <td className="td hidden text-xs xl:table-cell">{fmtDateTime(u.last_login)}</td>
                <td className="td"><div className="flex justify-end gap-1">
                  <Button size="sm" variant="ghost" icon={<Pencil className="h-3.5 w-3.5" />} onClick={() => setEditing(u)}>Editar</Button>
                  <Button size="sm" variant="ghost" icon={<KeyRound className="h-3.5 w-3.5" />} onClick={() => reset(u)}>Contraseña</Button>
                  <Button size="sm" variant={u.activo ? "secondary" : "success"} onClick={() => toggle(u)}>{u.activo ? "Desactivar" : "Activar"}</Button>
                </div></td>
              </tr>))}
            </tbody></table></div>
        )}
      </Card>
      {editing !== undefined && <UserForm user={editing} onClose={() => setEditing(undefined)} onSaved={() => { setEditing(undefined); reload(); }} />}
    </>
  );
}
