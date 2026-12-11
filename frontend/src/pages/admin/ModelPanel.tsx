import { BarChart3, BrainCircuit, Check, Cpu, Database, Layers, RefreshCw, Save, Server, Siren, Sparkles } from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";
import { Alert, Badge, Button, Card, Field, PageHeader, Spinner, cx } from "../../components/ui";
import { api } from "../../lib/api";
import { fmtDateTime } from "../../lib/format";
import { useApi } from "../../lib/hooks";

interface FindingCfg { key: string; name_es: string; threshold_present: number; threshold_doubtful: number; prompts: string[]; negatives: string[]; urgent?: boolean }
type Mode = "zero_shot" | "zero_shot_rag" | "probe" | "ensemble";
interface ModePreset { weights: { w_zero_shot: number; w_rag: number; w_probe: number }; val_auc_macro: number | null; val_f1_macro: number | null }
interface Cfg { version: number; fusion: { w_zero_shot: number; w_rag: number; w_probe?: number }; inference?: { mode?: Mode; probe_version?: string };
  modes?: Partial<Record<Mode, ModePreset>>; urgent?: { findings: string[] };
  rag: { k: number; k_votes: number }; heatmap: { method: string; bbox_threshold: number }; findings: FindingCfg[] }
interface TestModel { label: string; auc_macro: number | null; f1_macro: number | null; auc_macro_ci95?: number[] | null; f1_macro_ci95?: number[] | null }
interface Status {
  health: { status: string; models_loaded?: boolean; model_version?: string; device?: { device: string; gpu_name: string | null; cuda_available: boolean; torch_version: string };
    ollama?: { reachable: boolean; model: string; model_available: boolean; version: string | null; loaded_models: string[] }; index?: { cases: number; validated: number; knowledge: number; knowledge_docs: number }; error?: string };
  info: { vision_model?: string; text_embedding_model?: string; llm_model?: string; config_version?: number; config_updated_at?: string | null; config_updated_by?: string | null; error?: string;
    inference_mode?: Mode; probe?: { version: string; arch: string; created: string | null; val_auc_macro: number | null } | null;
    test_metrics?: { created: string; n_test: number; models: Record<string, TestModel> } | null };
}

const MODES: { key: Mode; label: string; desc: string }[] = [
  { key: "zero_shot", label: "Zero-shot", desc: "Solo BiomedCLIP con prompts (sin entrenamiento)." },
  { key: "zero_shot_rag", label: "Zero-shot + RAG", desc: "Zero-shot combinado con los votos de casos similares." },
  { key: "probe", label: "Linear probe", desc: "Cabeza entrenada sobre BiomedCLIP congelado." },
  { key: "ensemble", label: "Ensamble", desc: "Zero-shot + RAG + linear probe, pesos elegidos en validación." },
];
const pct = (x: number | null | undefined) => (x == null ? "—" : x.toFixed(3));

function StatusTile({ icon, title, ok, children }: { icon: ReactNode; title: string; ok: boolean | null; children: ReactNode }) {
  return (
    <div className="card p-4">
      <div className="mb-2 flex items-center justify-between">
        <span className="flex items-center gap-2 text-sm font-semibold text-slate-800">{icon}{title}</span>
        <span className={cx("h-2.5 w-2.5 rounded-full", ok === null ? "bg-slate-300" : ok ? "bg-emerald-500" : "bg-red-500")} aria-label={ok ? "operativo" : "con problemas"} />
      </div>
      <div className="space-y-0.5 text-xs text-slate-600">{children}</div>
    </div>
  );
}

export default function ModelPanel() {
  const status = useApi<Status>("/admin/model/status");
  const cfgApi = useApi<{ config: Cfg; history: { version: number; created_by: string; comment: string; active: boolean; created_at: string }[] }>("/admin/model/config");
  const [cfg, setCfg] = useState<Cfg | null>(null);
  const [comment, setComment] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  const [msg, setMsg] = useState<{ tone: "green" | "red"; text: string } | null>(null);
  const [open, setOpen] = useState<string | null>(null);
  useEffect(() => { if (cfgApi.data) setCfg(structuredClone(cfgApi.data.config)); }, [cfgApi.data]);

  const h = status.data?.health;
  const mode: Mode = cfg?.inference?.mode ?? "zero_shot_rag";
  const urgent = new Set(cfg?.urgent?.findings ?? []);
  const toggleUrgent = (key: string) => {
    if (!cfg) return;
    const next = new Set(urgent);
    if (next.has(key)) next.delete(key); else next.add(key);
    setCfg({ ...cfg, urgent: { findings: cfg.findings.map((f) => f.key).filter((k) => next.has(k)) } });
  };
  const wsum = cfg ? (cfg.fusion.w_zero_shot || 0) + (cfg.fusion.w_rag || 0) + (cfg.fusion.w_probe || 0) : 1;
  async function applyMode(m: Mode) {
    setBusy(`mode-${m}`); setMsg(null);
    try {
      const r = await api<{ version: number }>("/admin/model/mode", { method: "PUT", json: { mode: m } });
      setMsg({ tone: "green", text: `Modo «${MODES.find((x) => x.key === m)?.label}» aplicado con sus pesos y umbrales calibrados en validación (versión ${r.version}).` });
      cfgApi.reload(); status.reload();
    } catch (e) { setMsg({ tone: "red", text: (e as Error).message }); } finally { setBusy(null); }
  }
  const upd = (key: string, patch: Partial<FindingCfg>) => cfg && setCfg({ ...cfg, findings: cfg.findings.map((f) => (f.key === key ? { ...f, ...patch } : f)) });

  async function save() {
    if (!cfg) return;
    setBusy("save"); setMsg(null);
    try {
      const r = await api<{ version: number }>("/admin/model/config", { method: "PUT", json: { config: cfg, comment: comment || "Ajuste desde el panel de mantenimiento" } });
      setMsg({ tone: "green", text: `Configuración guardada como versión ${r.version}. Se aplica desde el siguiente análisis.` });
      setComment(""); cfgApi.reload(); status.reload();
    } catch (e) { setMsg({ tone: "red", text: (e as Error).message }); } finally { setBusy(null); }
  }
  async function reindex() {
    setBusy("reindex"); setMsg(null);
    try {
      const r = await api<{ base_chunks: number; uploaded_chunks: number }>("/admin/model/reindex", { method: "POST" });
      setMsg({ tone: "green", text: `Índice de conocimiento reconstruido: ${r.base_chunks} fragmentos base y ${r.uploaded_chunks} subidos. Estadísticas zero-shot recalculadas.` });
      status.reload();
    } catch (e) { setMsg({ tone: "red", text: (e as Error).message }); } finally { setBusy(null); }
  }

  return (
    <>
      <PageHeader title="Mantenimiento del modelo" subtitle="Estado de los servicios de IA, umbrales y prompts por hallazgo, e índice RAG."
        actions={<><Button variant="secondary" icon={<RefreshCw className="h-4 w-4" />} onClick={() => status.reload()}>Actualizar estado</Button>
          <Button variant="secondary" loading={busy === "reindex"} icon={<Database className="h-4 w-4" />} onClick={reindex}>Reindexar conocimiento</Button></>} />
      {msg && <div className="mb-4"><Alert tone={msg.tone}>{msg.text}</Alert></div>}
      {status.loading && !status.data ? <Spinner /> : (
        <div className="mb-5 grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
          <StatusTile icon={<Server className="h-4 w-4 text-brand-700" />} title="ai-service" ok={h ? h.status === "ok" : null}>
            <p>Estado: <strong>{h?.status === "ok" ? "operativo" : h?.status ?? "—"}</strong></p>
            <p>Versión: {h?.model_version ?? "—"}</p><p>Visión: BiomedCLIP ViT-B/16</p>
          </StatusTile>
          <StatusTile icon={<Sparkles className="h-4 w-4 text-violet-600" />} title="LLM (Ollama)" ok={h?.ollama ? h.ollama.reachable && h.ollama.model_available : null}>
            <p>Modelo: <strong>{h?.ollama?.model ?? "—"}</strong></p>
            <p>{h?.ollama?.reachable ? `Ollama ${h.ollama.version ?? ""} accesible` : "Ollama no accesible (respaldo: plantillas)"}</p>
            <p>{h?.ollama?.model_available ? (h.ollama.loaded_models.length ? "Cargado en memoria" : "Descargado, en espera") : "Modelo no descargado"}</p>
          </StatusTile>
          <StatusTile icon={<Cpu className="h-4 w-4 text-amber-600" />} title="Dispositivo" ok={h?.device ? true : null}>
            <p>En uso: <strong>{h?.device?.device?.toUpperCase() ?? "—"}</strong></p>
            <p>GPU: {h?.device?.gpu_name ?? "no disponible"}</p><p>PyTorch {h?.device?.torch_version ?? "—"}</p>
          </StatusTile>
          <StatusTile icon={<Database className="h-4 w-4 text-emerald-600" />} title="Índice RAG" ok={h?.index ? h.index.cases > 0 : null}>
            <p>Casos: <strong>{h?.index?.cases ?? 0}</strong> ({h?.index?.validated ?? 0} validados por médicos)</p>
            <p>Conocimiento: {h?.index?.knowledge ?? 0} fragmentos / {h?.index?.knowledge_docs ?? 0} documentos</p>
            <p>Config. activa: v{status.data?.info?.config_version ?? "—"}</p>
          </StatusTile>
        </div>
      )}
      {cfg && (
        <div className="mb-5 grid gap-5 xl:grid-cols-[1fr_1fr]">
          <Card title={<span className="flex items-center gap-2"><Layers className="h-4 w-4 text-brand-700" />Modo de inferencia</span>}>
            <div className="grid gap-2 sm:grid-cols-2">
              {MODES.map((m) => {
                const pr = cfg.modes?.[m.key];
                const active = mode === m.key;
                return (
                  <div key={m.key} className={cx("rounded-lg border p-3 transition", active ? "border-brand-600 bg-brand-50 ring-1 ring-brand-600" : "border-slate-200")}>
                    <div className="flex items-center justify-between gap-2">
                      <p className="font-semibold text-slate-800">{m.label}</p>
                      {active ? <Badge tone="green"><Check className="mr-0.5 inline h-3 w-3" />Activo</Badge> : (
                        <Button variant="secondary" disabled={!pr} loading={busy === `mode-${m.key}`} onClick={() => applyMode(m.key)}>Aplicar</Button>)}
                    </div>
                    <p className="mt-1 text-xs text-slate-500">{m.desc}</p>
                    <p className="mt-2 text-xs text-slate-600">{pr ? <>Validación: AUC macro <strong>{pct(pr.val_auc_macro)}</strong> · F1 macro <strong>{pct(pr.val_f1_macro)}</strong></> : "Sin calibrar: ejecute make train-probe"}</p>
                    {pr && <p className="text-[11px] text-slate-400">Pesos ZS {pr.weights.w_zero_shot} · RAG {pr.weights.w_rag} · probe {pr.weights.w_probe}</p>}
                  </div>
                );
              })}
            </div>
            <p className="mt-3 text-xs text-slate-500">Al aplicar un modo se guardan sus pesos y umbrales por hallazgo (elegidos en el conjunto de validación) como nueva versión; luego puede ajustarlos abajo.
              {status.data?.info?.probe ? ` Linear probe cargado: ${status.data.info.probe.version} (${status.data.info.probe.arch}).` : " Linear probe no cargado."}</p>
          </Card>
          <Card title={<span className="flex items-center gap-2"><BarChart3 className="h-4 w-4 text-brand-700" />Métricas en prueba (make eval)</span>} padded={false}>
            {status.data?.info?.test_metrics ? (
              <div className="overflow-x-auto"><table className="w-full text-sm">
                <thead className="bg-slate-50"><tr><th className="th">Modelo</th><th className="th">AUC macro (IC 95 %)</th><th className="th">F1 macro (IC 95 %)</th></tr></thead>
                <tbody className="divide-y divide-slate-100">{Object.entries(status.data.info.test_metrics.models).map(([k, m]) => (
                  <tr key={k}><td className="td">{m.label}</td>
                    <td className="td whitespace-nowrap"><strong>{pct(m.auc_macro)}</strong> <span className="text-xs text-slate-400">{m.auc_macro_ci95 ? `[${m.auc_macro_ci95.map((x) => x.toFixed(2)).join("–")}]` : ""}</span></td>
                    <td className="td whitespace-nowrap"><strong>{pct(m.f1_macro)}</strong> <span className="text-xs text-slate-400">{m.f1_macro_ci95 ? `[${m.f1_macro_ci95.map((x) => x.toFixed(2)).join("–")}]` : ""}</span></td></tr>))}
                </tbody></table>
                <p className="px-4 py-2 text-xs text-slate-500">n = {status.data.info.test_metrics.n_test} estudios de prueba (nunca usados para entrenar ni calibrar) · {fmtDateTime(status.data.info.test_metrics.created)}</p>
              </div>
            ) : <p className="p-4 text-sm text-slate-500">Aún no hay métricas. Ejecute <code>make eval</code> para generarlas en reports/metrics.md.</p>}
          </Card>
        </div>
      )}
      {!cfg ? <Spinner /> : (
        <div className="grid gap-5 xl:grid-cols-[1fr_300px]">
          <Card title={<span className="flex items-center gap-2"><BrainCircuit className="h-4 w-4 text-brand-700" />Umbrales, urgencia y prompts por hallazgo · versión activa {cfg.version}</span>}>
            <div className="mb-4 grid gap-3 sm:grid-cols-3">
              <Field label="Pesos de la fusión" hint={`Normalizados: ZS ${((cfg.fusion.w_zero_shot || 0) / (wsum || 1)).toFixed(2)} · RAG ${((cfg.fusion.w_rag || 0) / (wsum || 1)).toFixed(2)} · probe ${((cfg.fusion.w_probe || 0) / (wsum || 1)).toFixed(2)}`}>
                <div className="grid grid-cols-3 gap-1.5">
                  {(["w_zero_shot", "w_rag", "w_probe"] as const).map((k) => (
                    <input key={k} type="number" min={0} max={1} step={0.05} className="input px-2" aria-label={`Peso ${k}`} value={cfg.fusion[k] ?? 0}
                      onChange={(e) => setCfg({ ...cfg, fusion: { ...cfg.fusion, [k]: Number(e.target.value) } })} />))}
                </div>
              </Field>
              <Field label="Casos similares (k)"><input type="number" min={1} max={20} className="input" value={cfg.rag.k} onChange={(e) => setCfg({ ...cfg, rag: { ...cfg.rag, k: Number(e.target.value) } })} /></Field>
              <Field label="Método del mapa">
                <select className="input" value={cfg.heatmap.method} onChange={(e) => setCfg({ ...cfg, heatmap: { ...cfg.heatmap, method: e.target.value } })}>
                  <option value="gradcam">Grad-CAM sobre el ViT</option><option value="patch_sim">Similitud parche-texto</option>
                </select>
              </Field>
            </div>
            <div className="overflow-x-auto"><table className="w-full">
              <thead className="bg-slate-50"><tr><th className="th">Hallazgo</th><th className="th">Umbral presente</th><th className="th">Umbral dudoso</th><th className="th" title="Si queda «presente», el estudio se marca URGENTE">Urgente</th><th className="th">Prompts</th></tr></thead>
              <tbody className="divide-y divide-slate-100">{cfg.findings.map((f) => (
                <tr key={f.key} className="align-top">
                  <td className="td"><p className="font-medium">{f.name_es}</p><p className="text-xs text-slate-400">{f.key}</p></td>
                  <td className="td"><input type="number" min={0.01} max={0.99} step={0.01} className="input w-24" value={f.threshold_present} aria-label={`Umbral presente de ${f.name_es}`} onChange={(e) => upd(f.key, { threshold_present: Number(e.target.value) })} /></td>
                  <td className="td"><input type="number" min={0.01} max={0.99} step={0.01} className="input w-24" value={f.threshold_doubtful} aria-label={`Umbral dudoso de ${f.name_es}`} onChange={(e) => upd(f.key, { threshold_doubtful: Number(e.target.value) })} /></td>
                  <td className="td">
                    {f.key !== "normal" && (
                      <label className="inline-flex cursor-pointer items-center gap-1.5 text-xs">
                        <input type="checkbox" className="h-4 w-4 accent-red-600" checked={urgent.has(f.key)} onChange={() => toggleUrgent(f.key)} aria-label={`Marcar ${f.name_es} como urgente`} />
                        {urgent.has(f.key) && <Siren className="h-3.5 w-3.5 text-red-600" />}
                      </label>)}
                  </td>
                  <td className="td w-1/2">
                    <button className="text-xs font-medium text-brand-700 hover:underline" onClick={() => setOpen(open === f.key ? null : f.key)}>{open === f.key ? "Ocultar" : `Editar (${f.prompts.length} positivos / ${f.negatives.length} negativos)`}</button>
                    {open === f.key && (
                      <div className="mt-2 grid gap-2 animate-fadein">
                        <Field label="Prompts positivos (uno por línea, en inglés)"><textarea className="input min-h-[80px] font-mono text-xs" value={f.prompts.join("\n")} onChange={(e) => upd(f.key, { prompts: e.target.value.split("\n").filter((x) => x.trim()) })} /></Field>
                        <Field label="Prompts de negación"><textarea className="input min-h-[80px] font-mono text-xs" value={f.negatives.join("\n")} onChange={(e) => upd(f.key, { negatives: e.target.value.split("\n").filter((x) => x.trim()) })} /></Field>
                      </div>
                    )}
                  </td>
                </tr>))}
              </tbody></table></div>
            <div className="mt-4 flex flex-wrap items-end gap-3 border-t border-slate-100 pt-4">
              <Field label="Comentario del cambio" className="min-w-[240px] flex-1"><input className="input" value={comment} onChange={(e) => setComment(e.target.value)} placeholder="Ej.: subir umbral de cardiomegalia" /></Field>
              <Button loading={busy === "save"} icon={<Save className="h-4 w-4" />} onClick={save}>Guardar nueva versión</Button>
            </div>
          </Card>
          <Card title="Historial de configuración" padded={false}>
            <ul className="max-h-[560px] divide-y divide-slate-100 overflow-auto">
              {cfgApi.data?.history.map((hh) => (
                <li key={hh.version} className="px-4 py-3 text-sm">
                  <div className="flex items-center justify-between"><span className="font-medium">Versión {hh.version}</span>{hh.active && <Badge tone="green">Activa</Badge>}</div>
                  <p className="text-xs text-slate-500">{fmtDateTime(hh.created_at)} · {hh.created_by}</p>
                  {hh.comment && <p className="mt-0.5 text-xs text-slate-600">{hh.comment}</p>}
                </li>
              ))}
              {!cfgApi.data?.history.length && <li className="px-4 py-6 text-center text-sm text-slate-500">Usando la configuración base (findings.yaml)</li>}
            </ul>
          </Card>
        </div>
      )}
    </>
  );
}
