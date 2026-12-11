import { CalendarDays, CheckCircle2, ClipboardList, FileClock, ScanLine, Siren } from "lucide-react";
import { Link } from "react-router-dom";
import { Alert, Badge, Button, Card, Empty, PageHeader, Spinner, Stat, UrgentBadge, apptTone, cx } from "../../components/ui";
import { useAuth } from "../../lib/auth";
import { APPT_LABEL, fmtDateTime, fmtLongDay, fmtTime } from "../../lib/format";
import { useApi } from "../../lib/hooks";
import type { Appointment, Study } from "../../lib/types";

interface Dash {
  citas_hoy: Appointment[]; estudios_pendientes: Study[];
  informes_por_firmar: { id: number; study_id: number; paciente: string; created_at: string; pendientes: number; total: number; urgente?: boolean; hallazgos_urgentes?: string[] }[];
  resumen: { citas_hoy: number; pendientes: number; por_firmar: number; firmados_hoy: number; urgentes?: number };
}

export default function DoctorHome() {
  const { user } = useAuth();
  const { data, error, loading } = useApi<Dash>("/dashboard/medico");
  if (loading && !data) return <Spinner />;
  if (error) return <Alert>{error}</Alert>;
  if (!data) return null;
  return (
    <>
      <PageHeader title={`Buen día, ${user?.nombre.split(" ").slice(0, 2).join(" ")}`} subtitle={fmtLongDay()}
        actions={<Link to="/medico/analisis"><Button icon={<ScanLine className="h-4 w-4" />}>Nuevo análisis IA</Button></Link>} />
      {!!data.resumen.urgentes && (
        <div className="mb-4 flex items-center gap-3 rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800" role="alert">
          <Siren className="h-5 w-5 shrink-0 text-red-600" />
          <span><strong>{data.resumen.urgentes} {data.resumen.urgentes === 1 ? "estudio urgente" : "estudios urgentes"}</strong> según el triaje de IA (neumotórax, edema o derrame u otros configurados). Aparecen primero en la bandeja; la urgencia debe confirmarse clínicamente.</span>
        </div>
      )}
      <div className="mb-5 grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <Stat label="Citas de hoy" value={data.resumen.citas_hoy} icon={<CalendarDays className="h-5 w-5" />} />
        <Stat label="Estudios pendientes" value={data.resumen.pendientes} icon={<ClipboardList className="h-5 w-5" />} tone="amber" />
        <Stat label="Informes por firmar" value={data.resumen.por_firmar} icon={<FileClock className="h-5 w-5" />} tone="violet" />
        <Stat label="Firmados hoy" value={data.resumen.firmados_hoy} icon={<CheckCircle2 className="h-5 w-5" />} tone="green" />
      </div>
      <div className="grid gap-5 xl:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)]">
        <Card title="Citas del día" padded={false}>
          {data.citas_hoy.length === 0 ? <Empty icon={<CalendarDays className="h-5 w-5" />} title="No tiene citas programadas hoy" /> : (
            <table className="w-full">
              <thead className="bg-slate-50"><tr><th className="th">Hora</th><th className="th">Paciente</th><th className="th">Motivo</th><th className="th">Estado</th></tr></thead>
              <tbody className="divide-y divide-slate-100">
                {data.citas_hoy.map((a) => (
                  <tr key={a.id} className="hover:bg-slate-50">
                    <td className="td whitespace-nowrap font-medium tabular-nums">{fmtTime(a.fecha_hora)}</td>
                    <td className="td whitespace-nowrap"><Link className="font-medium text-brand-800 hover:underline" to={`/medico/pacientes/${a.patient_id}`}>{a.paciente}</Link></td>
                    <td className="td max-w-[22rem] text-slate-600"><span className="line-clamp-2" title={a.motivo}>{a.motivo}</span></td>
                    <td className="td"><Badge tone={apptTone(a.estado)}>{APPT_LABEL[a.estado]}</Badge></td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </Card>
        <div className="space-y-5">
          <Card title="Estudios pendientes de informar" padded={false}>
            {data.estudios_pendientes.length === 0 ? <Empty title="Sin estudios pendientes" /> : (
              <ul className="divide-y divide-slate-100">
                {data.estudios_pendientes.map((s) => (
                  <li key={s.id} className={cx("flex items-center justify-between gap-3 px-4 py-3", s.urgente && "border-l-4 border-red-500 bg-red-50/60")}>
                    <div className="min-w-0"><p className="flex items-center gap-1.5 truncate text-sm font-medium">{s.paciente}{s.urgente && <UrgentBadge findings={s.hallazgos_urgentes} />}</p><p className="truncate text-xs text-slate-500">{s.indicacion || s.modalidad} · {fmtDateTime(s.created_at)}</p></div>
                    <Link to={`/medico/analisis/${s.id}`}><Button size="sm" icon={<ScanLine className="h-3.5 w-3.5" />}>Analizar</Button></Link>
                  </li>
                ))}
              </ul>
            )}
          </Card>
          <Card title="Informes por firmar" padded={false}>
            {data.informes_por_firmar.length === 0 ? <Empty title="No hay borradores pendientes" /> : (
              <ul className="divide-y divide-slate-100">
                {data.informes_por_firmar.map((r) => (
                  <li key={r.id} className={cx("flex items-center justify-between gap-3 px-4 py-3", r.urgente && "border-l-4 border-red-500 bg-red-50/60")}>
                    <div><p className="flex items-center gap-1.5 text-sm font-medium">{r.paciente}{r.urgente && <UrgentBadge findings={r.hallazgos_urgentes} />}</p><p className="text-xs text-slate-500">{r.total - r.pendientes} de {r.total} oraciones revisadas</p></div>
                    <Link to={`/medico/analisis/${r.study_id}`}><Button size="sm" variant="secondary">Revisar</Button></Link>
                  </li>
                ))}
              </ul>
            )}
          </Card>
        </div>
      </div>
    </>
  );
}
