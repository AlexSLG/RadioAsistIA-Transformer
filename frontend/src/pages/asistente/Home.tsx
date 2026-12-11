import { CalendarDays, CalendarPlus, ClipboardList, Upload, Users } from "lucide-react";
import { Link } from "react-router-dom";
import { Alert, Badge, Button, Card, Empty, PageHeader, Spinner, Stat, apptTone } from "../../components/ui";
import { APPT_LABEL, fmtLongDay, fmtTime } from "../../lib/format";
import { useApi } from "../../lib/hooks";
import type { Appointment } from "../../lib/types";

export default function AssistantHome() {
  const { data, error, loading } = useApi<{ citas_hoy: Appointment[]; por_estado: Record<string, number>; pacientes: number; estudios_pendientes: number }>("/dashboard/asistente");
  if (loading && !data) return <Spinner />;
  if (error) return <Alert>{error}</Alert>;
  if (!data) return null;
  return (
    <>
      <PageHeader title="Recepción" subtitle={fmtLongDay()}
        actions={<>
          <Link to="/asistente/estudios"><Button variant="secondary" icon={<Upload className="h-4 w-4" />}>Cargar radiografía</Button></Link>
          <Link to="/asistente/agenda?nueva=1"><Button icon={<CalendarPlus className="h-4 w-4" />}>Agendar cita</Button></Link>
        </>} />
      <div className="mb-5 grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <Stat label="Citas de hoy" value={data.citas_hoy.length} icon={<CalendarDays className="h-5 w-5" />} />
        <Stat label="En espera" value={data.por_estado.en_espera ?? 0} icon={<ClipboardList className="h-5 w-5" />} tone="amber" />
        <Stat label="Pacientes registrados" value={data.pacientes} icon={<Users className="h-5 w-5" />} tone="violet" />
        <Stat label="Estudios pendientes" value={data.estudios_pendientes} icon={<Upload className="h-5 w-5" />} tone="green" />
      </div>
      <Card title="Citas del día" padded={false} action={<Link to="/asistente/agenda" className="text-sm font-medium text-brand-700 hover:underline">Ver agenda</Link>}>
        {data.citas_hoy.length === 0 ? <Empty icon={<CalendarDays className="h-5 w-5" />} title="No hay citas para hoy" /> : (
          <table className="w-full"><thead className="bg-slate-50"><tr><th className="th">Hora</th><th className="th">Paciente</th><th className="th">Médico</th><th className="th">Motivo</th><th className="th">Estado</th></tr></thead>
            <tbody className="divide-y divide-slate-100">{data.citas_hoy.map((a) => (
              <tr key={a.id}><td className="td whitespace-nowrap font-medium tabular-nums">{fmtTime(a.fecha_hora)}</td>
                <td className="td whitespace-nowrap"><Link className="font-medium text-brand-800 hover:underline" to={`/asistente/pacientes/${a.patient_id}`}>{a.paciente}</Link></td>
                <td className="td whitespace-nowrap">{a.medico}</td><td className="td max-w-[22rem] text-slate-600"><span className="line-clamp-2" title={a.motivo}>{a.motivo}</span></td><td className="td"><Badge tone={apptTone(a.estado)}>{APPT_LABEL[a.estado]}</Badge></td></tr>))}
            </tbody></table>
        )}
      </Card>
    </>
  );
}
