import { Search, UserPlus, Users } from "lucide-react";
import { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import PatientForm from "../components/PatientForm";
import { Alert, Button, Card, Empty, PageHeader, Spinner } from "../components/ui";
import { useAuth } from "../lib/auth";
import { fmtDate } from "../lib/format";
import { useApi } from "../lib/hooks";
import type { Patient } from "../lib/types";

export default function PatientsList() {
  const { user } = useAuth();
  const nav = useNavigate();
  const base = user?.rol === "medico" ? "/medico" : "/asistente";
  const [q, setQ] = useState("");
  const [debounced, setDebounced] = useState("");
  const [open, setOpen] = useState(false);
  useEffect(() => { const t = setTimeout(() => setDebounced(q), 250); return () => clearTimeout(t); }, [q]);
  const { data, error, loading } = useApi<Patient[]>(`/patients${debounced ? `?q=${encodeURIComponent(debounced)}` : ""}`);

  return (
    <>
      <PageHeader title="Pacientes" subtitle="Busque por nombre, apellido o DNI."
        actions={<Button icon={<UserPlus className="h-4 w-4" />} onClick={() => setOpen(true)}>Registrar paciente</Button>} />
      <Card padded={false}>
        <div className="border-b border-slate-100 p-3">
          <div className="relative max-w-md">
            <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-400" aria-hidden />
            <input className="input pl-9" value={q} onChange={(e) => setQ(e.target.value)} placeholder="Buscar paciente..." aria-label="Buscar paciente" />
          </div>
        </div>
        {error && <div className="p-3"><Alert>{error}</Alert></div>}
        {loading && !data ? <Spinner /> : data && data.length === 0 ? <Empty icon={<Users className="h-5 w-5" />} title="No se encontraron pacientes" /> : (
          <div className="overflow-x-auto">
            <table className="w-full">
              <thead className="bg-slate-50"><tr><th className="th">Paciente</th><th className="th">DNI</th><th className="th">Edad</th><th className="th">Nacimiento</th><th className="th">Teléfono</th><th className="th">Estudios</th></tr></thead>
              <tbody className="divide-y divide-slate-100">
                {data?.map((p) => (
                  <tr key={p.id} className="cursor-pointer hover:bg-slate-50" onClick={() => nav(`${base}/pacientes/${p.id}`)}>
                    <td className="td"><Link to={`${base}/pacientes/${p.id}`} className="font-medium text-brand-800 hover:underline">{p.apellidos}, {p.nombres}</Link></td>
                    <td className="td tabular-nums">{p.dni}</td>
                    <td className="td">{p.edad ?? "—"} {p.edad != null && "años"}</td>
                    <td className="td">{fmtDate(p.fecha_nacimiento)}</td>
                    <td className="td">{p.telefono ?? "—"}</td>
                    <td className="td">{typeof p.estudios === "number" ? p.estudios : 0}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
      {open && <PatientForm open onClose={() => setOpen(false)} onSaved={(p) => { setOpen(false); nav(`${base}/pacientes/${p.id}`); }} />}
    </>
  );
}
