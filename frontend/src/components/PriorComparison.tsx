import { ArrowLeftRight, History } from "lucide-react";
import { useState } from "react";
import { fmtDate, fmtDateTime } from "../lib/format";
import { useApi } from "../lib/hooks";
import type { Analysis } from "../lib/types";
import XrayViewer from "./XrayViewer";
import { Badge, Button, Card, Modal, cx } from "./ui";

type Evolution = "nuevo" | "persiste" | "resuelto";
interface PriorData {
  prior: null | { study_id: number; report_id: number; fecha: string; firmado_en: string | null; medico: string | null; image_path: string;
    impresion: string | null; texto_final: string | null; heatmaps: Record<string, string>; boxes: Record<string, number[] | null> };
  current_source?: string | null;
  comparison?: { finding_id: string; name: string; evolucion: Evolution; previo: string | null; actual: string | null }[];
  summary?: Record<Evolution, number>;
}

const EVO: Record<Evolution, { label: string; tone: "red" | "amber" | "green"; desc: string }> = {
  nuevo: { label: "Nuevo", tone: "red", desc: "No estaba en el informe previo" },
  persiste: { label: "Persiste", tone: "amber", desc: "Ya estaba en el informe previo" },
  resuelto: { label: "Resuelto", tone: "green", desc: "Estaba en el informe previo y ya no se detecta" },
};

/** Tarjeta + vista lado a lado con el último estudio firmado del paciente (nuevo / persiste / resuelto). */
export default function PriorComparison({ studyId, imagePath, analysis, reportVersion }: { studyId: number; imagePath: string; analysis: Analysis; reportVersion?: string }) {
  const { data } = useApi<PriorData>(`/studies/${studyId}/prior${reportVersion ? `?v=${encodeURIComponent(reportVersion)}` : ""}`);
  const [open, setOpen] = useState(false);
  const [focus, setFocus] = useState<string | null>(null);
  const [opacity, setOpacity] = useState(0.55);
  if (!data?.prior) return null;
  const p = data.prior;
  const rows = data.comparison ?? [];
  const curMap = focus ? analysis.heatmaps[focus] : null;
  const prevMap = focus ? p.heatmaps[focus] : null;
  const label = focus ? rows.find((r) => r.finding_id === focus)?.name : null;
  return (
    <>
      <Card title={<span className="flex items-center gap-2"><History className="h-4 w-4 text-brand-700" />Estudio previo · {fmtDate(p.fecha)}</span>}
        action={<Button size="sm" variant="secondary" icon={<ArrowLeftRight className="h-3.5 w-3.5" />} onClick={() => setOpen(true)}>Comparar</Button>}>
        {rows.length === 0 ? <p className="text-sm text-slate-500">Sin hallazgos patológicos en ninguno de los dos estudios.</p> : (
          <ul className="flex flex-wrap gap-1.5">
            {rows.map((r) => (
              <li key={r.finding_id}><Badge tone={EVO[r.evolucion].tone}>{r.name}: {EVO[r.evolucion].label.toLowerCase()}</Badge></li>
            ))}
          </ul>
        )}
        <p className="mt-2 text-[11px] text-slate-400">Informe previo firmado por {p.medico ?? "—"} el {fmtDateTime(p.firmado_en)}. Estudio actual según {data.current_source ?? "—"}.</p>
      </Card>
      <Modal open={open} onClose={() => setOpen(false)} title={`Comparación con el estudio del ${fmtDate(p.fecha)}`} size="xl">
        <div className="grid gap-4 lg:grid-cols-2">
          <div>
            <p className="mb-1.5 text-xs font-semibold uppercase tracking-wide text-slate-500">Previo · {fmtDate(p.fecha)} (firmado)</p>
            <XrayViewer imagePath={p.image_path} overlayPath={prevMap} box={focus ? p.boxes[focus] : null} label={prevMap ? label : null}
              opacity={opacity} onOpacity={setOpacity} heightClass="h-[52vh] min-h-[320px]" hint="Mapa del hallazgo seleccionado (si estaba en el informe previo)" />
          </div>
          <div>
            <p className="mb-1.5 text-xs font-semibold uppercase tracking-wide text-slate-500">Actual · {fmtDate(analysis.created_at)}</p>
            <XrayViewer imagePath={imagePath} overlayPath={curMap} box={focus ? analysis.boxes[focus] : null} label={curMap ? label : null}
              tone="red" opacity={opacity} onOpacity={setOpacity} heightClass="h-[52vh] min-h-[320px]" hint="Mapa del hallazgo seleccionado en el estudio actual" />
          </div>
        </div>
        <div className="mt-4 overflow-x-auto">
          <table className="w-full text-sm">
            <thead className="bg-slate-50"><tr><th className="th">Hallazgo</th><th className="th">Evolución</th><th className="th">Informe previo (firmado)</th><th className="th">Estudio actual</th></tr></thead>
            <tbody className="divide-y divide-slate-100">
              {rows.map((r) => (
                <tr key={r.finding_id} onMouseEnter={() => setFocus(r.finding_id)} onMouseLeave={() => setFocus(null)}
                  className={cx("cursor-default", focus === r.finding_id && "bg-brand-50")}>
                  <td className="td font-medium">{r.name}</td>
                  <td className="td" title={EVO[r.evolucion].desc}><Badge tone={EVO[r.evolucion].tone}>{EVO[r.evolucion].label}</Badge></td>
                  <td className="td text-slate-600">{r.previo ?? <span className="text-slate-400">No descrito</span>}</td>
                  <td className="td text-slate-600">{r.actual ? (r.actual === "dudoso" ? "Dudoso" : "Presente") : <span className="text-slate-400">No detectado</span>}</td>
                </tr>
              ))}
              {rows.length === 0 && <tr><td className="td text-slate-500" colSpan={4}>Sin hallazgos patológicos en ninguno de los dos estudios.</td></tr>}
            </tbody>
          </table>
          <p className="mt-2 text-xs text-slate-500">Impresión previa: {p.impresion || "—"}</p>
          <p className="mt-1 text-[11px] text-slate-400">Pase el cursor por una fila para ver el mapa de calor en ambos estudios. La evolución compara el informe firmado previo con {data.current_source ?? "el estudio actual"}; debe confirmarla el médico.</p>
        </div>
      </Modal>
    </>
  );
}
