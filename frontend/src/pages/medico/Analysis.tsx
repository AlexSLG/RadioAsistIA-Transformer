import { BookOpen, Check, CheckCircle2, ChevronDown, Circle, Clock, Cpu, FileDown, FileSignature, ImagePlus, Loader2, Pencil, RotateCcw, ScanLine, Sparkles, Undo2, UploadCloud, X } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState, type DragEvent, type FormEvent } from "react";
import { Link, useNavigate, useParams, useSearchParams } from "react-router-dom";
import ChatAssistant from "../../components/ChatAssistant";
import PriorComparison from "../../components/PriorComparison";
import XrayViewer from "../../components/XrayViewer";
import { Alert, Badge, Button, Card, Disclaimer, Empty, Field, PageHeader, ProbBar, Spinner, UrgentBadge, cx, statusTone, studyTone } from "../../components/ui";
import { api, downloadFile } from "../../lib/api";
import { fmtDateTime, ms, pct, SECTION_LABEL, STATUS_LABEL, STUDY_LABEL } from "../../lib/format";
import { useApi, useAuthImage } from "../../lib/hooks";
import type { Analysis as AnalysisT, Finding, JobStatus, Patient, Report, Sentence, SimilarCase, Study } from "../../lib/types";

/* ============================ Selección / carga de estudio ============================ */
function NewAnalysis() {
  const nav = useNavigate();
  const pend = useApi<Study[]>("/studies?estado=pendiente");
  const drafts = useApi<Study[]>("/studies?estado=analizado");
  const patients = useApi<Patient[]>("/patients");
  const [patientId, setPatientId] = useState("");
  const [indicacion, setIndicacion] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [over, setOver] = useState(false);

  const pick = (f?: File | null) => {
    if (!f) return;
    if (!["image/png", "image/jpeg"].includes(f.type)) { setError("Solo se aceptan imágenes PNG o JPG."); return; }
    if (f.size > 10 * 1024 * 1024) { setError("La imagen supera 10 MB."); return; }
    setError(null);
    setFile(f);
    setPreview(URL.createObjectURL(f));
  };
  const onDrop = (e: DragEvent) => { e.preventDefault(); setOver(false); pick(e.dataTransfer.files?.[0]); };

  async function submit(e: FormEvent) {
    e.preventDefault();
    if (!file || !patientId) return;
    setBusy(true);
    setError(null);
    try {
      const fd = new FormData();
      fd.append("patient_id", patientId);
      if (indicacion) fd.append("indicacion", indicacion);
      fd.append("image", file);
      const s = await api<Study>("/studies", { method: "POST", body: fd });
      nav(`/medico/analisis/${s.id}?auto=1`);
    } catch (err) {
      setError((err as Error).message);
      setBusy(false);
    }
  }

  const StudyList = ({ items, empty }: { items: Study[] | null; empty: string }) =>
    !items ? <Spinner /> : items.length === 0 ? <Empty title={empty} /> : (
      <ul className="divide-y divide-slate-100">
        {items.map((s) => (
          <li key={s.id}>
            <Link to={`/medico/analisis/${s.id}`} className="flex items-center gap-3 px-1 py-3 hover:bg-slate-50">
              <div className="rounded-lg bg-slate-100 p-2 text-slate-500"><ScanLine className="h-5 w-5" /></div>
              <div className="min-w-0 flex-1">
                <p className="truncate text-sm font-medium text-slate-800">{s.paciente}</p>
                <p className="truncate text-xs text-slate-500">{s.indicacion || s.modalidad} · {fmtDateTime(s.created_at)}</p>
              </div>
              <Badge tone={studyTone(s.estado)}>{STUDY_LABEL[s.estado]}</Badge>
            </Link>
          </li>
        ))}
      </ul>
    );

  return (
    <>
      <PageHeader title="Análisis IA de radiografía" subtitle="Suba una radiografía de tórax frontal o elija un estudio pendiente de un paciente." />
      <div className="grid gap-5 lg:grid-cols-[1.2fr_1fr]">
        <Card title="Nueva radiografía">
          <form onSubmit={submit} className="space-y-4">
            <Field label="Paciente">
              <select className="input" value={patientId} onChange={(e) => setPatientId(e.target.value)} required>
                <option value="">Seleccione un paciente...</option>
                {patients.data?.map((p) => <option key={p.id} value={p.id}>{p.apellidos}, {p.nombres} — DNI {p.dni}</option>)}
              </select>
            </Field>
            <div onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)} onDrop={onDrop}
              className={cx("flex flex-col items-center justify-center rounded-xl border-2 border-dashed p-6 text-center transition-colors", over ? "border-brand-500 bg-brand-50" : "border-slate-300 bg-slate-50")}>
              {preview ? (
                <img src={preview} alt="Vista previa" className="mb-3 max-h-56 rounded-lg shadow" />
              ) : (
                <UploadCloud className="mb-2 h-10 w-10 text-slate-400" aria-hidden />
              )}
              <p className="text-sm text-slate-600">{file ? file.name : "Arrastre la radiografía aquí o"}</p>
              <label className="mt-2 cursor-pointer text-sm font-medium text-brand-700 hover:underline">
                {file ? "Cambiar imagen" : "seleccione un archivo"}
                <input type="file" accept="image/png,image/jpeg" className="sr-only" onChange={(e) => pick(e.target.files?.[0])} />
              </label>
              <p className="mt-1 text-xs text-slate-400">PNG o JPG · máx. 10 MB · se eliminan los metadatos al subir</p>
            </div>
            <Field label="Indicación clínica (opcional)">
              <input className="input" value={indicacion} onChange={(e) => setIndicacion(e.target.value)} placeholder="Ej.: tos y fiebre de 4 días" maxLength={300} />
            </Field>
            {error && <Alert>{error}</Alert>}
            <Button type="submit" size="lg" className="w-full" loading={busy} disabled={!file || !patientId} icon={<Sparkles className="h-4 w-4" />}>
              Subir y analizar con IA
            </Button>
          </form>
        </Card>
        <div className="space-y-5">
          <Card title="Estudios pendientes de informar" padded={false}><div className="px-3"><StudyList items={pend.data} empty="No hay estudios pendientes" /></div></Card>
          <Card title="Borradores por firmar" padded={false}><div className="px-3"><StudyList items={drafts.data} empty="No hay borradores pendientes" /></div></Card>
        </div>
      </div>
    </>
  );
}

/* ============================ Progreso por etapas ============================ */
function Progress({ job, elapsed }: { job: JobStatus | null; elapsed: number }) {
  const stages = job?.stages ?? [
    { key: "analizando_imagen", label: "Analizando imagen" }, { key: "buscando_casos", label: "Buscando casos similares" },
    { key: "generando_mapas", label: "Generando mapas de calor" }, { key: "redactando_informe", label: "Redactando informe" }];
  const idx = job?.stage_index ?? -1;
  return (
    <div className="card mx-auto max-w-xl p-6 animate-slideup" role="status" aria-live="polite">
      <div className="mb-4 flex items-center justify-between">
        <h2 className="text-base font-semibold text-slate-900">Analizando la radiografía…</h2>
        <span className="flex items-center gap-1 text-sm tabular-nums text-slate-500"><Clock className="h-4 w-4" />{elapsed} s</span>
      </div>
      <ol className="space-y-3">
        {stages.map((s, i) => {
          const done = i < idx, current = i === idx || (idx === -1 && i === 0);
          return (
            <li key={s.key} className="flex items-center gap-3">
              {done ? <CheckCircle2 className="h-5 w-5 text-emerald-500" /> : current ? <Loader2 className="h-5 w-5 animate-spin text-brand-600" /> : <Circle className="h-5 w-5 text-slate-300" />}
              <span className={cx("text-sm", done ? "text-slate-500" : current ? "font-medium text-slate-900" : "text-slate-400")}>{s.label}</span>
            </li>
          );
        })}
      </ol>
      <div className="mt-5 h-1.5 overflow-hidden rounded-full bg-slate-100">
        <div className="h-full rounded-full bg-gradient-to-r from-brand-500 to-brand-700 transition-all duration-700" style={{ width: `${Math.max(6, ((idx + 0.5) / stages.length) * 100)}%` }} />
      </div>
      <p className="mt-3 text-xs text-slate-500">En CPU el análisis completo puede tardar algunas decenas de segundos. Si el LLM no responde a tiempo, el informe se redacta con plantillas.</p>
    </div>
  );
}

/* ============================ Oración del informe ============================ */
const ACTION_STYLE: Record<string, string> = {
  pendiente: "border-l-slate-300 bg-white", aceptada: "border-l-emerald-500 bg-emerald-50/40",
  editada: "border-l-sky-500 bg-sky-50/40", rechazada: "border-l-red-400 bg-red-50/40",
};

function SentenceRow({ s, finding, hasMap, active, readOnly, onHover, onPin, onReview }: {
  s: Sentence; finding?: Finding; hasMap: boolean; active: boolean; readOnly: boolean;
  onHover: (fid: string | null) => void; onPin: () => void; onReview: (accion: Sentence["accion"], texto?: string) => Promise<void>;
}) {
  const [editing, setEditing] = useState(false);
  const [text, setText] = useState(s.texto_final ?? s.texto_ia);
  const [busy, setBusy] = useState(false);
  const shown = s.accion === "editada" ? s.texto_final : s.texto_ia;
  const act = async (a: Sentence["accion"], t?: string) => { setBusy(true); try { await onReview(a, t); setEditing(false); } finally { setBusy(false); } };

  return (
    <li onMouseEnter={() => onHover(s.finding_id)} onMouseLeave={() => onHover(null)} onFocus={() => onHover(s.finding_id)}
      className={cx("group rounded-lg border border-l-4 border-slate-200 p-3 transition-all", ACTION_STYLE[s.accion], active && "ring-2 ring-brand-400 shadow-md")}>
      <div className="flex items-start gap-2">
        <button type="button" onClick={onPin} className="min-w-0 flex-1 text-left" aria-label="Mostrar zona de esta oración en la imagen">
          {editing ? null : (
            <p className={cx("text-sm leading-relaxed text-slate-800", s.accion === "rechazada" && "text-slate-400 line-through")}>{shown}</p>
          )}
          <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
            {finding && <Badge tone={statusTone(finding.status)}>{finding.name} · {pct(finding.probability)}</Badge>}
            {s.finding_id === "normal" && !finding && <Badge tone="green">Sin hallazgos</Badge>}
            {hasMap ? <span className="text-[11px] text-brand-700">● zona en la imagen</span> : s.finding_id ? null : <span className="text-[11px] text-slate-400">Sin región asociada</span>}
            {s.accion === "editada" && <Badge tone="blue">Editada por el médico</Badge>}
            {(s.fuentes.source_case_ids?.length ?? 0) > 0 && <span className="text-[11px] text-slate-500">{s.fuentes.source_case_ids!.length} caso(s) de apoyo</span>}
          </div>
        </button>
        {!readOnly && !editing && (
          <div className="flex shrink-0 gap-1">
            {s.accion !== "pendiente" ? (
              <button onClick={() => act("pendiente")} disabled={busy} className="rounded-md p-1.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700" title="Deshacer revisión" aria-label="Deshacer revisión"><Undo2 className="h-4 w-4" /></button>
            ) : (
              <>
                <button onClick={() => act("aceptada")} disabled={busy} className="rounded-md p-1.5 text-emerald-600 hover:bg-emerald-100" title="Aceptar" aria-label="Aceptar oración"><Check className="h-4 w-4" /></button>
                <button onClick={() => { setText(shown ?? ""); setEditing(true); }} disabled={busy} className="rounded-md p-1.5 text-sky-600 hover:bg-sky-100" title="Editar" aria-label="Editar oración"><Pencil className="h-4 w-4" /></button>
                <button onClick={() => act("rechazada")} disabled={busy} className="rounded-md p-1.5 text-red-500 hover:bg-red-100" title="Rechazar" aria-label="Rechazar oración"><X className="h-4 w-4" /></button>
              </>
            )}
          </div>
        )}
      </div>
      {editing && (
        <div className="mt-1 space-y-2">
          <textarea className="input min-h-[84px]" value={text} onChange={(e) => setText(e.target.value)} autoFocus aria-label="Texto corregido" />
          {s.accion !== "editada" && <p className="text-xs text-slate-500">Texto original de la IA: <span className="italic">{s.texto_ia}</span></p>}
          <div className="flex justify-end gap-2">
            <Button size="sm" variant="ghost" onClick={() => setEditing(false)}>Cancelar</Button>
            <Button size="sm" loading={busy} disabled={!text.trim()} onClick={() => act("editada", text.trim())}>Guardar corrección</Button>
          </div>
        </div>
      )}
    </li>
  );
}

/* ============================ Caso similar ============================ */
function CaseCard({ c, highlight }: { c: SimilarCase; highlight: boolean }) {
  const { url } = useAuthImage(c.image_path);
  const [open, setOpen] = useState(false);
  return (
    <li className={cx("rounded-lg border p-2.5 transition-all", highlight ? "border-brand-400 bg-brand-50/60 ring-1 ring-brand-300" : "border-slate-200")}>
      <div className="flex gap-3">
        <div className="h-16 w-16 shrink-0 overflow-hidden rounded-md bg-slate-900">{url && <img src={url} alt="Miniatura del caso similar" className="h-full w-full object-cover" />}</div>
        <div className="min-w-0 flex-1">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-semibold text-slate-700">Caso #{c.id}</span>
            <span className="text-xs tabular-nums text-brand-700">similitud {pct(c.similarity)}</span>
          </div>
          <div className="mt-1 flex flex-wrap gap-1">{c.labels_es.map((l) => <Badge key={l} tone={l.startsWith("Sin hallazgos") ? "green" : "violet"}>{l}</Badge>)}</div>
          <button onClick={() => setOpen(!open)} className="mt-1 flex items-center gap-0.5 text-[11px] font-medium text-slate-500 hover:text-brand-700" aria-expanded={open}>
            <ChevronDown className={cx("h-3 w-3 transition-transform", open && "rotate-180")} />{c.origin === "validado" ? "Ver informe validado" : "Ver informe original (inglés)"}
          </button>
        </div>
      </div>
      {open && (
        <div className="mt-2 space-y-1 rounded-md bg-slate-50 p-2 text-xs text-slate-600 animate-fadein" lang={c.report_lang}>
          {c.findings_text && <p><span className="font-semibold">Hallazgos:</span> {c.findings_text}</p>}
          {c.impression && <p><span className="font-semibold">Impresión:</span> {c.impression}</p>}
          <p className="text-[10px] text-slate-400">Fuente: {c.source}{c.license ? ` · ${c.license}` : ""}</p>
        </div>
      )}
    </li>
  );
}

/* ============================ Espacio de trabajo ============================ */
function Workspace({ report, setReport, onReanalyze }: { report: Report; setReport: (r: Report) => void; onReanalyze: () => void }) {
  const a = report.analysis as AnalysisT;
  const [hover, setHover] = useState<string | null>(null);
  const [pinned, setPinned] = useState<string | null>(() => a.findings.find((f) => a.heatmaps[f.finding_id])?.finding_id ?? null);
  const [hoverSentence, setHoverSentence] = useState<Sentence | null>(null);
  const [opacity, setOpacity] = useState(0.6);
  const [propose, setPropose] = useState(false);
  const [signing, setSigning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showKnowledge, setShowKnowledge] = useState(false);
  const readOnly = report.estado === "firmado";
  const fmap = useMemo(() => Object.fromEntries(a.findings.map((f) => [f.finding_id, f])), [a]);
  const active = hover && a.heatmaps[hover] ? hover : pinned;
  const activeF = active ? fmap[active] : undefined;
  const reviewed = report.sentences.filter((s) => s.accion !== "pendiente").length;
  const total = report.sentences.length;
  const highlightCases = new Set(hoverSentence?.fuentes.source_case_ids ?? []);
  const sorted = [...a.findings].sort((x, y) => y.probability - x.probability);

  async function review(s: Sentence, accion: Sentence["accion"], texto?: string) {
    setError(null);
    try {
      const upd = await api<Sentence>(`/reports/${report.id}/sentences/${s.id}`, { method: "PATCH", json: { accion, texto_final: texto } });
      setReport({ ...report, sentences: report.sentences.map((x) => (x.id === s.id ? upd : x)) });
    } catch (e) { setError((e as Error).message); }
  }
  async function acceptAll() {
    for (const s of report.sentences.filter((x) => x.accion === "pendiente")) await review(s, "aceptada");
    const r = await api<Report>(`/reports/${report.id}`);
    setReport(r);
  }
  async function sign() {
    setSigning(true);
    setError(null);
    try { setReport(await api<Report>(`/reports/${report.id}/sign`, { method: "POST", json: { proponer_caso: propose } })); }
    catch (e) { setError((e as Error).message); }
    finally { setSigning(false); }
  }

  const tone = activeF?.status === "presente" ? "red" : activeF?.status === "dudoso" ? "amber" : "brand";
  const study = report.study!;

  return (
    <div className="grid gap-4 2xl:grid-cols-[minmax(0,1.3fr)_minmax(0,1fr)_minmax(0,0.85fr)] lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
      {/* Columna 1: visor (fijo al desplazar, para ver la zona de cada oración) */}
      <div className="space-y-3 lg:sticky lg:top-20 lg:row-span-2 lg:self-start 2xl:row-span-1">
        <XrayViewer imagePath={study.image_path} overlayPath={active ? a.heatmaps[active] : null} box={active ? a.boxes[active] : null}
          label={activeF ? `${activeF.name} · ${pct(activeF.probability)}` : null} tone={tone} opacity={opacity} onOpacity={setOpacity}
          hint="Pase el cursor sobre una oración o un hallazgo para ver su zona" />
        <div className="card flex flex-wrap items-center gap-x-5 gap-y-2 px-4 py-3 text-xs text-slate-600">
          <span><strong className="text-slate-800">{study.paciente}</strong> · DNI {study.paciente_dni}</span>
          {study.indicacion && <span>Indicación: {study.indicacion}</span>}
          <span className="flex items-center gap-1"><Cpu className="h-3.5 w-3.5" />{a.model_version} · {a.device?.toUpperCase()} · config v{a.config_version}</span>
        </div>
      </div>

      {/* Columna 2: informe */}
      <div className="space-y-3">
        <Card title={<span className="flex items-center gap-2"><FileSignature className="h-4 w-4 text-brand-700" />Informe preliminar</span>}
          action={<div className="flex items-center gap-2">
            <Badge tone={a.generation_mode === "llm" ? "violet" : "amber"}>{a.generation_mode === "llm" ? `Modo LLM · ${a.llm?.model ?? ""}` : "Modo plantilla"}</Badge>
            {readOnly ? <Badge tone="green">Firmado</Badge> : <Badge tone="slate">Borrador</Badge>}
          </div>}>
          <Disclaimer compact />
          {a.generation_mode === "plantilla" && a.llm?.error && (
            <p className="mt-2 text-xs text-amber-700">El LLM no estuvo disponible ({a.llm.error.slice(0, 90)}); se usó el respaldo de plantillas.</p>
          )}
          {(["tecnica", "hallazgos", "impresion"] as const).map((sec) => {
            const items = report.sentences.filter((s) => s.seccion === sec);
            if (!items.length) return null;
            return (
              <div key={sec} className="mt-4">
                <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">{SECTION_LABEL[sec]}</h3>
                <ul className="space-y-2">
                  {items.map((s) => (
                    <SentenceRow key={s.id} s={s} finding={s.finding_id ? fmap[s.finding_id] : undefined} hasMap={!!(s.finding_id && a.heatmaps[s.finding_id])}
                      active={!!s.finding_id && s.finding_id === active} readOnly={readOnly}
                      onHover={(fid) => { setHover(fid); setHoverSentence(fid !== null || s.seccion === "impresion" ? s : null); }}
                      onPin={() => s.finding_id && a.heatmaps[s.finding_id] && setPinned(s.finding_id)}
                      onReview={(acc, t) => review(s, acc, t)} />
                  ))}
                </ul>
              </div>
            );
          })}
          {error && <div className="mt-3"><Alert>{error}</Alert></div>}
          {readOnly ? (
            <div className="mt-4"><Alert tone="green" title="Informe firmado">
              Firmado por {report.medico} el {fmtDateTime(report.firmado_en)}. Ya está disponible en la historia del paciente.{" "}
              <Link className="font-medium underline" to={`/medico/pacientes/${study.patient_id}`}>Ver ficha</Link>
              <div className="mt-2"><Button size="sm" variant="secondary" icon={<FileDown className="h-3.5 w-3.5" />}
                onClick={() => downloadFile(`/reports/${report.id}/pdf`, `informe_${report.id}.pdf`).catch((e) => setError((e as Error).message))}>Descargar PDF</Button></div>
            </Alert></div>
          ) : (
            <div className="mt-5 space-y-3 border-t border-slate-100 pt-4">
              <div className="flex items-center justify-between text-sm">
                <span className="text-slate-600">Revisadas <strong>{reviewed}</strong> de {total}</span>
                {reviewed < total && <button onClick={acceptAll} className="text-xs font-medium text-brand-700 hover:underline">Aceptar todas las pendientes</button>}
              </div>
              <div className="h-1.5 overflow-hidden rounded-full bg-slate-100"><div className="h-full bg-emerald-500 transition-all" style={{ width: `${(reviewed / total) * 100}%` }} /></div>
              <label className="flex items-start gap-2 text-sm text-slate-700">
                <input type="checkbox" className="mt-0.5 h-4 w-4 accent-brand-700" checked={propose} onChange={(e) => setPropose(e.target.checked)} />
                <span>Proponer este caso validado para el índice RAG <span className="block text-xs text-slate-500">El Administrador decidirá si se incorpora (aprendizaje sin reentrenar).</span></span>
              </label>
              <div className="flex flex-wrap gap-2">
                <Button className="flex-1" size="lg" variant="success" disabled={reviewed < total} loading={signing} onClick={sign} icon={<FileSignature className="h-4 w-4" />}>
                  Firmar informe
                </Button>
                <Button variant="secondary" size="lg" onClick={onReanalyze} icon={<RotateCcw className="h-4 w-4" />} title="Volver a analizar con la configuración actual">Reanalizar</Button>
              </div>
              {reviewed < total && <p className="text-xs text-slate-500">Para firmar, acepte ✓, edite ✎ o rechace ✕ cada oración.</p>}
            </div>
          )}
        </Card>
      </div>

      {/* Columna 3: hallazgos, casos similares, tiempos */}
      <div className="space-y-3">
        <div className="grid gap-3">
          <PriorComparison studyId={study.id} imagePath={study.image_path} analysis={a} reportVersion={`${report.id}-${report.estado}`} />
          <Card title="Hallazgos detectados" action={<span className="text-[11px] text-slate-400" title="Modo de inferencia configurado por el Administrador">{MODE_LABEL[(a as { inference_mode?: string }).inference_mode ?? ""] ?? ""}</span>}>
            <ul className="space-y-2.5">
              {sorted.map((f) => {
                const hasMap = !!a.heatmaps[f.finding_id];
                return (
                  <li key={f.finding_id} onMouseEnter={() => hasMap && setHover(f.finding_id)} onMouseLeave={() => setHover(null)}>
                    <button type="button" disabled={!hasMap} onClick={() => setPinned(f.finding_id)} className={cx("w-full rounded-md p-1.5 text-left", hasMap && "hover:bg-slate-50", active === f.finding_id && "bg-brand-50")}>
                      <div className="mb-1 flex items-center justify-between gap-2 text-sm">
                        <span className={cx("font-medium", f.status === "ausente" ? "text-slate-500" : "text-slate-800")}>{f.name}{f.urgent && f.status !== "ausente" && <Badge tone="red" className="ml-1.5">Urgente</Badge>}</span>
                        <span className="flex items-center gap-2"><span className="tabular-nums text-xs text-slate-600">{pct(f.probability)}</span><Badge tone={statusTone(f.status)}>{STATUS_LABEL[f.status]}</Badge></span>
                      </div>
                      <ProbBar value={f.probability} status={f.status} />
                      <SourceBreakdown s={f.sources} />
                    </button>
                  </li>
                );
              })}
            </ul>
          </Card>
          <Card title={`Casos similares (${a.similar_cases.length})`}>
            {a.similar_cases.length === 0 ? <Empty title="El índice RAG está vacío" /> : (
              <ul className="space-y-2">{a.similar_cases.map((c) => <CaseCard key={c.id} c={c} highlight={highlightCases.has(c.id)} />)}</ul>
            )}
            <p className="mt-2 text-[11px] text-slate-400">Al pasar el cursor sobre una oración se resaltan los casos que la respaldan.</p>
          </Card>
        </div>
        <Card title="Trazabilidad del análisis">
          <dl className="grid grid-cols-2 gap-x-4 gap-y-1.5 text-xs">
            {Object.entries(a.timings_ms).map(([k, v]) => (
              <div key={k} className="flex justify-between gap-2"><dt className="text-slate-500">{({ imagen_ms: "Imagen", rag_casos_ms: "Casos RAG", mapas_ms: "Mapas", rag_conocimiento_ms: "Conocimiento", informe_ms: "Informe", total_ms: "Total" } as Record<string, string>)[k] ?? k}</dt><dd className={cx("tabular-nums", k === "total_ms" ? "font-semibold text-slate-800" : "text-slate-700")}>{ms(v)}</dd></div>
            ))}
          </dl>
          <button onClick={() => setShowKnowledge(!showKnowledge)} className="mt-3 flex items-center gap-1 text-xs font-medium text-brand-700 hover:underline" aria-expanded={showKnowledge}>
            <BookOpen className="h-3.5 w-3.5" />Conocimiento recuperado ({a.knowledge.length})<ChevronDown className={cx("h-3 w-3", showKnowledge && "rotate-180")} />
          </button>
          {showKnowledge && (
            <ul className="mt-2 space-y-2 animate-fadein">
              {a.knowledge.map((k) => (
                <li key={k.id} className="rounded-md bg-slate-50 p-2 text-xs text-slate-600">
                  <p className="font-semibold text-slate-700">{k.title}</p>
                  <p className="mt-0.5 line-clamp-4 whitespace-pre-line">{k.content}</p>
                  <p className="mt-1 text-[10px] text-slate-400">{k.source}</p>
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>
    </div>
  );
}

/* ============================ Página ============================ */
const MODE_LABEL: Record<string, string> = { zero_shot: "Zero-shot", zero_shot_rag: "Zero-shot + RAG", probe: "Linear probe", ensemble: "Ensamble" };
const SOURCE_STYLE = [
  { key: "zero_shot", w: "w_zero_shot", label: "Zero-shot", color: "bg-sky-400" },
  { key: "rag_votes", w: "w_rag", label: "RAG", color: "bg-emerald-400" },
  { key: "probe", w: "w_probe", label: "Probe", color: "bg-violet-400" },
] as const;

/** Aporte de cada fuente a la probabilidad final: peso normalizado × probabilidad de la fuente. */
function SourceBreakdown({ s }: { s: Finding["sources"] }) {
  const parts = SOURCE_STYLE.map((x) => {
    const p = s[x.key as keyof typeof s] as number | null | undefined;
    const w = (s[x.w as keyof typeof s] as number | undefined) ?? 0;
    return { ...x, p, w, c: p == null ? 0 : p * w };
  }).filter((x) => x.w > 0 && x.p != null);
  return (
    <div className="mt-1" aria-label="Aporte de cada fuente">
      <div className="flex h-1.5 w-full overflow-hidden rounded-full bg-slate-100">
        {parts.map((x) => <span key={x.key} className={x.color} style={{ width: `${Math.max(x.c * 100, 0)}%` }} title={`${x.label}: ${pct(x.p)} × peso ${x.w.toFixed(2)} = ${pct(x.c)}`} />)}
      </div>
      <p className="mt-1 flex flex-wrap gap-x-2.5 text-[11px] text-slate-500">
        {parts.map((x) => (
          <span key={x.key} className="inline-flex items-center gap-1" title={`Probabilidad de la fuente × peso normalizado`}>
            <span className={cx("inline-block h-2 w-2 rounded-sm", x.color)} />{x.label} {pct(x.p)} <span className="text-slate-400">×{x.w.toFixed(2)}</span>
          </span>))}
      </p>
    </div>
  );
}

export default function Analysis() {
  const { studyId } = useParams();
  if (!studyId) return <NewAnalysis />;
  return <StudyAnalysis key={studyId} studyId={Number(studyId)} />;
}

function StudyAnalysis({ studyId }: { studyId: number }) {
  const [params, setParams] = useSearchParams();
  const [study, setStudy] = useState<Study | null>(null);
  const [report, setReport] = useState<Report | null>(null);
  const [job, setJob] = useState<JobStatus | null>(null);
  const [running, setRunning] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [opacity, setOpacity] = useState(0.6);
  const timer = useRef<number | null>(null);

  const load = useCallback(async () => {
    try {
      const s = await api<Study>(`/studies/${studyId}`);
      setStudy(s);
      if (s.report_id) setReport(await api<Report>(`/reports/${s.report_id}`));
    } catch (e) { setError((e as Error).message); }
  }, [studyId]);

  const start = useCallback(async () => {
    setError(null);
    setRunning(true);
    setJob(null);
    setElapsed(0);
    const t0 = Date.now();
    try {
      const j = await api<JobStatus>(`/studies/${studyId}/analyze`, { method: "POST" });
      const poll = async () => {
        setElapsed(Math.round((Date.now() - t0) / 1000));
        try {
          const st = await api<JobStatus>(`/studies/${studyId}/analyze/${j.job_id}`);
          setJob(st);
          if (st.status === "completado" && st.report_id) {
            setReport(await api<Report>(`/reports/${st.report_id}`));
            setStudy(await api<Study>(`/studies/${studyId}`));
            setRunning(false);
            return;
          }
          if (st.status === "error") { setError(st.error || "Error en el análisis"); setRunning(false); return; }
        } catch (e) { setError((e as Error).message); setRunning(false); return; }
        timer.current = window.setTimeout(poll, 1000);
      };
      poll();
    } catch (e) { setError((e as Error).message); setRunning(false); }
  }, [studyId]);

  useEffect(() => { load(); return () => { if (timer.current) clearTimeout(timer.current); }; }, [load]);
  useEffect(() => {
    if (study && !study.report_id && params.get("auto") === "1" && !running && !report) {
      setParams({}, { replace: true });
      start();
    }
  }, [study, params, running, report, start, setParams]);

  if (error && !study) return <Alert>{error}</Alert>;
  if (!study) return <Spinner />;

  return (
    <>
      <PageHeader title="Análisis IA de radiografía"
        subtitle={<span className="inline-flex flex-wrap items-center gap-2">{study.paciente} · {study.modalidad} · subido {fmtDateTime(study.created_at)}
          {study.urgente && study.estado !== "firmado" && <UrgentBadge findings={study.hallazgos_urgentes} />}</span>}
        actions={<Link to="/medico/analisis"><Button variant="secondary" icon={<ImagePlus className="h-4 w-4" />}>Otro estudio</Button></Link>} />
      {error && <div className="mb-4"><Alert>{error}</Alert></div>}
      {running ? (
        <Progress job={job} elapsed={elapsed} />
      ) : report?.analysis ? (
        <><Workspace report={report} setReport={setReport} onReanalyze={() => { setReport(null); start(); }} />
          <ChatAssistant reportId={report.id} /></>
      ) : (
        <div className="grid gap-5 lg:grid-cols-[1.4fr_1fr]">
          <XrayViewer imagePath={study.image_path} opacity={opacity} onOpacity={setOpacity} />
          <Card title="Estudio pendiente de análisis">
            <dl className="space-y-2 text-sm">
              <div><dt className="text-slate-500">Paciente</dt><dd className="font-medium">{study.paciente} (DNI {study.paciente_dni})</dd></div>
              <div><dt className="text-slate-500">Indicación</dt><dd>{study.indicacion || "—"}</dd></div>
              <div><dt className="text-slate-500">Médico asignado</dt><dd>{study.medico}</dd></div>
              {!!study.triaje?.hallazgos?.length && (
                <div><dt className="text-slate-500">Triaje de IA al subir</dt>
                  <dd className="mt-1 flex flex-wrap gap-1">{study.triaje.hallazgos.map((h) => <Badge key={h.finding_id} tone={statusTone(h.status as Finding["status"])}>{h.name} · {h.status}</Badge>)}</dd></div>)}
            </dl>
            <Button className="mt-5 w-full" size="lg" onClick={start} icon={<Sparkles className="h-4 w-4" />}>Analizar con IA</Button>
            <p className="mt-3 text-xs text-slate-500">Se obtendrán hallazgos con probabilidad, mapas de calor, casos similares y un informe preliminar en español.</p>
          </Card>
        </div>
      )}
    </>
  );
}
