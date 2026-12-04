import { BarChart3, BookPlus, Check, GraduationCap, X } from "lucide-react";
import { useState, type FormEvent } from "react";
import { Alert, Badge, Button, Card, Empty, Field, PageHeader, Spinner } from "../../components/ui";
import { api } from "../../lib/api";
import { fmtDateTime, pct } from "../../lib/format";
import { useApi, useAuthImage } from "../../lib/hooks";

interface Cand { id: number; estado: string; comentario: string | null; created_at: string; report_id: number; firmado_en: string; medico: string; texto_final: string; impresion_final: string; image_path: string; hallazgos: string[] }
interface Stats { por_hallazgo: { finding_id: string; aceptada: number; editada: number; rechazada: number; total: number; tasa_aceptada: number; tasa_editada: number; tasa_rechazada: number }[]; totales: Record<string, number>; informes_firmados: number }
const FINDING_ES: Record<string, string> = { normal: "Sin hallazgos", cardiomegalia: "Cardiomegalia", derrame_pleural: "Derrame pleural", consolidacion_neumonia: "Consolidación / neumonía", neumotorax: "Neumotórax", atelectasia: "Atelectasia", nodulo_masa: "Nódulo / masa", edema: "Edema" };

function Thumb({ path }: { path: string }) {
  const { url } = useAuthImage(path);
  return <div className="h-24 w-24 shrink-0 overflow-hidden rounded-lg bg-slate-900">{url && <img src={url} alt="Radiografía del caso propuesto" className="h-full w-full object-cover" />}</div>;
}

export default function Learning() {
  const cands = useApi<Cand[]>("/admin/candidates");
  const stats = useApi<Stats>("/admin/feedback-stats");
  const docs = useApi<{ documents: { doc_id: string; title: string; origin: string; chunks: number; created_at: string }[] }>("/admin/knowledge");
  const [msg, setMsg] = useState<{ tone: "green" | "red"; text: string } | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [title, setTitle] = useState("");
  const [fk, setFk] = useState("");

  async function review(c: Cand, action: "approve" | "reject") {
    setBusy(`${action}-${c.id}`); setMsg(null);
    try {
      await api(`/admin/candidates/${c.id}/${action}`, { method: "POST", json: {} });
      setMsg({ tone: "green", text: action === "approve" ? `Caso del informe #${c.report_id} incorporado al índice RAG. Desde ahora puede recuperarse como caso similar.` : "Candidato rechazado." });
      cands.reload();
    } catch (e) { setMsg({ tone: "red", text: (e as Error).message }); } finally { setBusy(null); }
  }
  async function upload(e: FormEvent) {
    e.preventDefault();
    if (!file) return;
    setBusy("upload"); setMsg(null);
    try {
      const fd = new FormData(); fd.append("file", file); if (title) fd.append("title", title); if (fk) fd.append("finding_key", fk);
      const r = await api<{ chunks: number }>("/admin/knowledge", { method: "POST", body: fd });
      setMsg({ tone: "green", text: `Documento indexado en ${r.chunks} fragmento(s).` }); setFile(null); setTitle(""); docs.reload();
    } catch (err) { setMsg({ tone: "red", text: (err as Error).message }); } finally { setBusy(null); }
  }

  return (
    <>
      <PageHeader title="Nuevos aprendizajes" subtitle="Mantenimiento del modelo vía RAG: el sistema mejora incorporando casos validados y conocimiento, sin reentrenar." />
      {msg && <div className="mb-4"><Alert tone={msg.tone}>{msg.text}</Alert></div>}
      <div className="grid gap-5 xl:grid-cols-[1.3fr_1fr]">
        <Card title={<span className="flex items-center gap-2"><GraduationCap className="h-4 w-4 text-brand-700" />Casos validados propuestos por médicos</span>}>
          {cands.loading && !cands.data ? <Spinner /> : !cands.data?.length ? <Empty title="No hay casos propuestos">Los médicos pueden proponer un caso al firmar un informe.</Empty> : (
            <ul className="space-y-3">{cands.data.map((c) => (
              <li key={c.id} className="flex gap-3 rounded-lg border border-slate-200 p-3">
                <Thumb path={c.image_path} />
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <p className="text-sm font-semibold">Informe #{c.report_id} · {c.medico}</p>
                    <Badge tone={c.estado === "aprobado" ? "green" : c.estado === "rechazado" ? "red" : "amber"}>{c.estado === "propuesto" ? "Pendiente" : c.estado === "aprobado" ? "Aprobado e indexado" : "Rechazado"}</Badge>
                  </div>
                  <div className="mt-1 flex flex-wrap gap-1">{c.hallazgos.map((h) => <Badge key={h} tone="violet">{FINDING_ES[h] ?? h}</Badge>)}</div>
                  <p className="mt-1 line-clamp-3 text-xs text-slate-600">{c.texto_final}</p>
                  <p className="mt-1 text-[11px] text-slate-400">Firmado {fmtDateTime(c.firmado_en)}</p>
                  {c.estado === "propuesto" && (
                    <div className="mt-2 flex gap-2">
                      <Button size="sm" variant="success" icon={<Check className="h-3.5 w-3.5" />} loading={busy === `approve-${c.id}`} onClick={() => review(c, "approve")}>Aprobar e indexar</Button>
                      <Button size="sm" variant="secondary" icon={<X className="h-3.5 w-3.5" />} loading={busy === `reject-${c.id}`} onClick={() => review(c, "reject")}>Rechazar</Button>
                    </div>
                  )}
                </div>
              </li>))}</ul>
          )}
        </Card>
        <div className="space-y-5">
          <Card title={<span className="flex items-center gap-2"><BookPlus className="h-4 w-4 text-brand-700" />Subir documento de conocimiento</span>}>
            <form onSubmit={upload} className="space-y-3">
              <label className="block rounded-lg border-2 border-dashed border-slate-300 bg-slate-50 p-4 text-center text-sm text-slate-600 hover:border-brand-400">
                {file ? file.name : "Seleccione un archivo .md o .txt"}
                <input type="file" accept=".md,.txt,text/plain,text/markdown" className="sr-only" onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
              </label>
              <Field label="Título (opcional)"><input className="input" value={title} onChange={(e) => setTitle(e.target.value)} /></Field>
              <Field label="Hallazgo relacionado (opcional)">
                <select className="input" value={fk} onChange={(e) => setFk(e.target.value)}><option value="">General</option>{Object.entries(FINDING_ES).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select>
              </Field>
              <Button type="submit" className="w-full" loading={busy === "upload"} disabled={!file}>Indexar documento</Button>
            </form>
            <ul className="mt-4 max-h-48 divide-y divide-slate-100 overflow-auto text-sm">
              {docs.data?.documents.map((d) => (
                <li key={d.doc_id} className="flex items-center justify-between py-1.5"><span className="truncate">{d.title}</span><span className="flex shrink-0 items-center gap-2 text-xs text-slate-500">{d.chunks} frag.<Badge tone={d.origin === "base" ? "slate" : "brand"}>{d.origin === "base" ? "base" : "subido"}</Badge></span></li>
              ))}
            </ul>
          </Card>
        </div>
      </div>
      <Card className="mt-5" title={<span className="flex items-center gap-2"><BarChart3 className="h-4 w-4 text-brand-700" />Estadísticas de feedback de los médicos ({stats.data?.informes_firmados ?? 0} informes firmados)</span>} padded={false}>
        {!stats.data?.por_hallazgo.length ? <Empty title="Aún no hay informes firmados" /> : (
          <div className="overflow-x-auto"><table className="w-full">
            <thead className="bg-slate-50"><tr><th className="th">Hallazgo</th><th className="th">Oraciones</th><th className="th">Aceptadas</th><th className="th">Editadas</th><th className="th">Rechazadas</th><th className="th w-1/3">Distribución</th></tr></thead>
            <tbody className="divide-y divide-slate-100">{stats.data.por_hallazgo.map((r) => (
              <tr key={r.finding_id}>
                <td className="td font-medium">{FINDING_ES[r.finding_id] ?? r.finding_id}</td><td className="td">{r.total}</td>
                <td className="td text-emerald-700">{pct(r.tasa_aceptada)}</td><td className="td text-sky-700">{pct(r.tasa_editada)}</td><td className="td text-red-600">{pct(r.tasa_rechazada)}</td>
                <td className="td"><div className="flex h-2.5 overflow-hidden rounded-full bg-slate-100">
                  <div className="bg-emerald-500" style={{ width: `${r.tasa_aceptada * 100}%` }} /><div className="bg-sky-500" style={{ width: `${r.tasa_editada * 100}%` }} /><div className="bg-red-400" style={{ width: `${r.tasa_rechazada * 100}%` }} />
                </div></td>
              </tr>))}
            </tbody></table></div>
        )}
      </Card>
    </>
  );
}
