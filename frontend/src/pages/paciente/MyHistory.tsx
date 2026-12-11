import { FileDown, FileHeart, MessageCircleHeart, Pill, Stethoscope } from "lucide-react";
import { useState } from "react";
import XrayViewer from "../../components/XrayViewer";
import { Alert, Badge, Button, Card, Empty, PageHeader, Spinner } from "../../components/ui";
import { api, downloadFile } from "../../lib/api";
import { fmtDate, fmtDateTime } from "../../lib/format";
import { useApi } from "../../lib/hooks";
import type { Encounter, Patient } from "../../lib/types";

interface PReport { id: number; firmado_en: string; medico: string; medico_colegiatura: string | null; modalidad: string; fecha_estudio: string; image_path: string; texto_final: string; impresion_final: string; oraciones: { id: number; seccion: string; texto: string; finding_id: string | null; hallazgo: string | null }[]; heatmaps: Record<string, string>; boxes: Record<string, number[] | null>; explicacion_paciente: string | null; explicacion_modo: string | null; }

function ReportCard({ r }: { r: PReport }) {
  const [active, setActive] = useState<string | null>(null);
  const [opacity, setOpacity] = useState(0.55);
  const [expl, setExpl] = useState<string | null>(r.explicacion_paciente);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [pdfBusy, setPdfBusy] = useState(false);
  async function pdf() {
    setPdfBusy(true); setError(null);
    try { await downloadFile(`/portal/reports/${r.id}/pdf`, `informe_${r.id}.pdf`); }
    catch (e) { setError((e as Error).message); } finally { setPdfBusy(false); }
  }
  async function explain() {
    setBusy(true); setError(null);
    try { setExpl((await api<{ text: string }>(`/portal/reports/${r.id}/explain`, { method: "POST" })).text); }
    catch (e) { setError((e as Error).message); } finally { setBusy(false); }
  }
  const sections: [string, string][] = [["tecnica", "Técnica"], ["hallazgos", "Hallazgos"], ["impresion", "Impresión"]];
  return (
    <Card title={<span className="flex items-center gap-2"><FileHeart className="h-4 w-4 text-brand-700" />{r.modalidad} · {fmtDate(r.fecha_estudio)}</span>}
      action={<span className="flex items-center gap-2"><Badge tone="green">Firmado por su médico</Badge>
        <Button size="sm" variant="secondary" loading={pdfBusy} onClick={pdf} icon={<FileDown className="h-3.5 w-3.5" />}>Descargar PDF</Button></span>}>
      <div className="grid gap-5 lg:grid-cols-[1fr_1.1fr]">
        <XrayViewer imagePath={r.image_path} overlayPath={active ? r.heatmaps[active] : null} box={active ? r.boxes[active] : null}
          label={active ? r.oraciones.find((o) => o.finding_id === active)?.hallazgo : null} opacity={opacity} onOpacity={setOpacity}
          heightClass="h-[46vh] min-h-[320px]" hint="Pase el cursor por un hallazgo para ver la zona" />
        <div className="space-y-4">
          {sections.map(([k, label]) => {
            const items = r.oraciones.filter((o) => o.seccion === k);
            if (!items.length) return null;
            return (
              <div key={k}>
                <h3 className="mb-1 text-xs font-semibold uppercase tracking-wide text-slate-500">{label}</h3>
                {items.map((o) => (
                  <p key={o.id} onMouseEnter={() => o.finding_id && r.heatmaps[o.finding_id] && setActive(o.finding_id)} onMouseLeave={() => setActive(null)}
                    className={`rounded-md px-2 py-1 text-sm leading-relaxed text-slate-700 ${o.finding_id && r.heatmaps[o.finding_id] ? "cursor-help hover:bg-brand-50" : ""}`}>{o.texto}</p>
                ))}
              </div>
            );
          })}
          <p className="text-xs text-slate-500">Firmado el {fmtDateTime(r.firmado_en)} por {r.medico}{r.medico_colegiatura ? ` (${r.medico_colegiatura})` : ""}.</p>
          <div className="rounded-xl border border-brand-100 bg-brand-50/60 p-4">
            <p className="mb-2 flex items-center gap-2 text-sm font-semibold text-brand-900"><MessageCircleHeart className="h-4 w-4" />Explicación en lenguaje sencillo</p>
            {expl ? <p className="text-sm leading-relaxed text-slate-700">{expl}</p> : (
              <Button size="sm" variant="secondary" loading={busy} onClick={explain}>Explicarme este informe</Button>
            )}
            {error && <div className="mt-2"><Alert>{error}</Alert></div>}
            <p className="mt-2 text-[11px] text-slate-500">Generada a partir del informe ya firmado por su médico. No reemplaza la consulta médica.</p>
          </div>
        </div>
      </div>
    </Card>
  );
}

export default function MyHistory() {
  const me = useApi<Patient>("/portal/me");
  const reports = useApi<PReport[]>("/portal/reports");
  const encounters = useApi<Encounter[]>("/portal/encounters");
  if (reports.loading && !reports.data) return <Spinner />;
  return (
    <>
      <PageHeader title="Mi historia" subtitle={me.data ? `${me.data.nombre_completo} · DNI ${me.data.dni}` : undefined} />
      {reports.error && <Alert>{reports.error}</Alert>}
      <div className="space-y-5">
        <Card title={<span className="flex items-center gap-2"><Pill className="h-4 w-4 text-brand-700" />Indicaciones de su médico</span>}>
          {!encounters.data?.length ? <Empty icon={<Stethoscope className="h-5 w-5" />} title="Aún no tiene indicaciones registradas" /> : (
            <ul className="space-y-3">{encounters.data.map((e) => (
              <li key={e.id} className="rounded-lg border border-slate-200 p-3">
                <div className="mb-1 flex flex-wrap justify-between gap-2 text-sm"><span className="font-medium">{e.motivo}</span><span className="text-xs text-slate-500">{fmtDate(e.fecha)} · {e.medico}</span></div>
                {e.diagnostico && <p className="text-sm text-slate-600"><span className="font-medium">Diagnóstico:</span> {e.diagnostico}</p>}
                {e.indicaciones && <p className="mt-1 rounded-md bg-emerald-50 p-2 text-sm text-emerald-900">{e.indicaciones}</p>}
              </li>))}</ul>
          )}
        </Card>
        <h2 className="pt-2 text-lg font-semibold text-slate-900">Mis informes de radiografía</h2>
        {!reports.data?.length ? (
          <Card><Empty icon={<FileHeart className="h-5 w-5" />} title="Aún no tiene informes firmados">Los resultados aparecen aquí solo después de que su médico los revisa y firma.</Empty></Card>
        ) : reports.data.map((r) => <ReportCard key={r.id} r={r} />)}
      </div>
    </>
  );
}
