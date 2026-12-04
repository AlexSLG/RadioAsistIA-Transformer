import { CalendarCheck, CalendarClock } from "lucide-react";
import { Badge, Card, Empty, PageHeader, Spinner, apptTone } from "../../components/ui";
import { APPT_LABEL, fmtDateTime } from "../../lib/format";
import { useApi } from "../../lib/hooks";
import type { Appointment } from "../../lib/types";

function List({ items, empty }: { items: Appointment[]; empty: string }) {
  if (!items.length) return <Empty title={empty} />;
  return (
    <ul className="divide-y divide-slate-100">{items.map((a) => (
      <li key={a.id} className="flex items-center justify-between gap-3 px-4 py-3">
        <div><p className="text-sm font-medium text-slate-800">{fmtDateTime(a.fecha_hora)}</p><p className="text-xs text-slate-500">{a.motivo} · {a.medico}</p></div>
        <Badge tone={apptTone(a.estado)}>{APPT_LABEL[a.estado]}</Badge>
      </li>))}</ul>
  );
}

export default function MyAppointments() {
  const { data, loading } = useApi<{ proximas: Appointment[]; pasadas: Appointment[] }>("/portal/appointments");
  if (loading && !data) return <Spinner />;
  return (
    <>
      <PageHeader title="Mis citas" subtitle="Para solicitar o reprogramar una cita, comuníquese con la recepción del consultorio." />
      <div className="grid gap-5 lg:grid-cols-2">
        <Card title={<span className="flex items-center gap-2"><CalendarClock className="h-4 w-4 text-brand-700" />Próximas</span>} padded={false}><List items={data?.proximas ?? []} empty="No tiene citas próximas" /></Card>
        <Card title={<span className="flex items-center gap-2"><CalendarCheck className="h-4 w-4 text-slate-500" />Pasadas</span>} padded={false}><List items={data?.pasadas ?? []} empty="Sin citas anteriores" /></Card>
      </div>
    </>
  );
}
