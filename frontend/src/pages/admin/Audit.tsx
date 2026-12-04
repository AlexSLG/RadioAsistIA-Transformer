import { History } from "lucide-react";
import { useState } from "react";
import { Badge, Card, Empty, PageHeader, Spinner } from "../../components/ui";
import { fmtDateTime, ROLE_LABEL } from "../../lib/format";
import { useApi } from "../../lib/hooks";

interface Row { id: number; fecha: string; usuario: string | null; rol: string | null; accion: string; entidad: string | null; entidad_id: string | null; detalle: Record<string, unknown> | null; ip: string | null }
const tone = (a: string) => (a.includes("firmado") ? "green" : a.includes("fallido") || a.includes("rechaz") ? "red" : a.includes("vist") ? "slate" : a.includes("edit") || a.includes("config") ? "amber" : "brand");

export default function AuditPage() {
  const [q, setQ] = useState("");
  const { data, loading } = useApi<Row[]>(`/admin/audit?limit=300${q ? `&user_email=${encodeURIComponent(q)}` : ""}`);
  return (
    <>
      <PageHeader title="Bitácora de auditoría" subtitle="Quién vio, editó o firmó qué y cuándo." />
      <Card padded={false}>
        <div className="border-b border-slate-100 p-3"><input className="input max-w-xs" placeholder="Filtrar por correo..." value={q} onChange={(e) => setQ(e.target.value)} aria-label="Filtrar por correo" /></div>
        {loading && !data ? <Spinner /> : !data?.length ? <Empty icon={<History className="h-5 w-5" />} title="Sin eventos" /> : (
          <div className="max-h-[70vh] overflow-auto"><table className="w-full">
            <thead className="sticky top-0 bg-slate-50"><tr><th className="th">Fecha</th><th className="th">Usuario</th><th className="th">Acción</th><th className="th">Entidad</th><th className="th">Detalle</th></tr></thead>
            <tbody className="divide-y divide-slate-100">{data.map((r) => (
              <tr key={r.id}>
                <td className="td whitespace-nowrap text-xs">{fmtDateTime(r.fecha)}</td>
                <td className="td text-xs">{r.usuario ?? "—"}<span className="block text-slate-400">{r.rol ? ROLE_LABEL[r.rol] : ""}</span></td>
                <td className="td"><Badge tone={tone(r.accion)}>{r.accion.replace(/_/g, " ")}</Badge></td>
                <td className="td text-xs">{r.entidad ?? "—"} {r.entidad_id ? `#${r.entidad_id}` : ""}</td>
                <td className="td max-w-md truncate text-xs text-slate-500" title={r.detalle ? JSON.stringify(r.detalle) : ""}>{r.detalle ? JSON.stringify(r.detalle) : ""}</td>
              </tr>))}
            </tbody></table></div>
        )}
      </Card>
    </>
  );
}
