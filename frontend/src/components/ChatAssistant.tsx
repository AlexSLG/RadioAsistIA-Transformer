import { BookOpen, Bot, Loader2, MessageSquareText, Send, X } from "lucide-react";
import { useEffect, useRef, useState, type FormEvent } from "react";
import { api } from "../lib/api";
import { cx } from "./ui";

interface Source { ref: string; tipo: "conocimiento" | "caso"; titulo: string; fuente: string | null; texto: string; similitud: number | null; citada: boolean }
interface Msg { role: "user" | "assistant"; content: string; sources?: Source[]; mode?: string }

const SUGGESTIONS = [
  "¿Qué signos radiográficos apoyan el hallazgo principal?",
  "¿Qué diagnósticos diferenciales debo considerar?",
  "¿Qué recomienda la literatura como siguiente paso?",
];

/** Panel lateral de consulta RAG para el médico: responde en español y cita conocimiento [C] y casos [K]. */
export default function ChatAssistant({ reportId }: { reportId: number }) {
  const [open, setOpen] = useState(false);
  const [msgs, setMsgs] = useState<Msg[]>([]);
  const [q, setQ] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const end = useRef<HTMLDivElement>(null);
  useEffect(() => { end.current?.scrollIntoView({ behavior: "smooth" }); }, [msgs, busy]);

  async function ask(text: string) {
    const question = text.trim();
    if (question.length < 3 || busy) return;
    setError(null); setQ("");
    const history = msgs.map((m) => ({ role: m.role, content: m.content }));
    setMsgs((m) => [...m, { role: "user", content: question }]);
    setBusy(true);
    try {
      const r = await api<{ answer: string; sources: Source[]; mode: string }>(`/reports/${reportId}/chat`, { method: "POST", json: { question, history } });
      setMsgs((m) => [...m, { role: "assistant", content: r.answer, sources: r.sources, mode: r.mode }]);
    } catch (e) { setError((e as Error).message); } finally { setBusy(false); }
  }
  const submit = (e: FormEvent) => { e.preventDefault(); ask(q); };

  return (
    <>
      <button onClick={() => setOpen(true)} aria-label="Abrir asistente de consulta"
        className={cx("fixed bottom-5 right-5 z-30 inline-flex items-center gap-2 rounded-full bg-brand-700 px-4 py-3 text-sm font-semibold text-white shadow-lg hover:bg-brand-800", open && "hidden")}>
        <MessageSquareText className="h-5 w-5" />Asistente
      </button>
      {open && (
        <aside className="fixed inset-y-0 right-0 z-40 flex w-full max-w-md flex-col border-l border-slate-200 bg-white shadow-2xl animate-fadein" aria-label="Asistente de consulta">
          <header className="flex items-center justify-between border-b border-slate-100 px-4 py-3">
            <div className="flex items-center gap-2"><Bot className="h-5 w-5 text-brand-700" /><div><p className="text-sm font-semibold text-slate-800">Asistente de consulta</p>
              <p className="text-[11px] text-slate-500">Base de conocimiento + casos similares de este análisis</p></div></div>
            <button onClick={() => setOpen(false)} className="rounded-md p-1 text-slate-400 hover:bg-slate-100" aria-label="Cerrar asistente"><X className="h-5 w-5" /></button>
          </header>
          <div className="flex-1 space-y-3 overflow-y-auto px-4 py-3">
            {msgs.length === 0 && (
              <div className="space-y-2">
                <p className="text-sm text-slate-600">Pregunte sobre los hallazgos, signos radiográficos o diferenciales. Las respuestas citan sus fuentes.</p>
                {SUGGESTIONS.map((s) => <button key={s} onClick={() => ask(s)} className="block w-full rounded-lg border border-slate-200 px-3 py-2 text-left text-sm text-slate-700 hover:border-brand-300 hover:bg-brand-50">{s}</button>)}
              </div>)}
            {msgs.map((m, i) => (
              <div key={i} className={cx("max-w-[92%] rounded-xl px-3 py-2 text-sm leading-relaxed", m.role === "user" ? "ml-auto bg-brand-700 text-white" : "bg-slate-100 text-slate-800")}>
                <p className="whitespace-pre-line">{m.content}</p>
                {m.sources && m.sources.length > 0 && (
                  <details className="mt-2 text-xs">
                    <summary className="cursor-pointer font-medium text-brand-700"><BookOpen className="mr-1 inline h-3.5 w-3.5" />Fuentes ({m.sources.filter((s) => s.citada).length} citadas de {m.sources.length})</summary>
                    <ul className="mt-1.5 space-y-1.5">{m.sources.map((s) => (
                      <li key={s.ref} className={cx("rounded-md border bg-white p-2", s.citada ? "border-brand-300" : "border-slate-200 opacity-70")}>
                        <p className="font-semibold text-slate-700">[{s.ref}] {s.titulo} <span className="font-normal text-slate-400">· {s.tipo}{s.similitud != null ? ` · sim. ${Number(s.similitud).toFixed(2)}` : ""}</span></p>
                        <p className="mt-0.5 line-clamp-3 text-slate-600">{s.texto}</p>
                      </li>))}</ul>
                  </details>)}
                {m.mode === "extractivo" && <p className="mt-1 text-[11px] text-amber-700">LLM no disponible: se muestran los fragmentos recuperados.</p>}
              </div>))}
            {busy && <p className="flex items-center gap-2 text-sm text-slate-500"><Loader2 className="h-4 w-4 animate-spin" />Consultando la base de conocimiento...</p>}
            {error && <p className="rounded-md bg-red-50 px-3 py-2 text-sm text-red-700">{error}</p>}
            <div ref={end} />
          </div>
          <form onSubmit={submit} className="border-t border-slate-100 p-3">
            <div className="flex gap-2">
              <input className="input flex-1" value={q} onChange={(e) => setQ(e.target.value)} placeholder="Escriba su pregunta..." maxLength={600} aria-label="Pregunta" disabled={busy} />
              <button type="submit" disabled={busy || q.trim().length < 3} className="rounded-lg bg-brand-700 px-3 text-white hover:bg-brand-800 disabled:opacity-50" aria-label="Enviar"><Send className="h-4 w-4" /></button>
            </div>
            <p className="mt-2 text-[11px] leading-snug text-slate-400">Apoyo para la consulta generado por IA. No reemplaza el juicio clínico ni modifica el informe.</p>
          </form>
        </aside>
      )}
    </>
  );
}
