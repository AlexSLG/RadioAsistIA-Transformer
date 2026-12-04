import { Eye, EyeOff, Lock, Mail, ScanLine, ShieldCheck, Sparkles } from "lucide-react";
import { useState, type FormEvent } from "react";
import { useNavigate } from "react-router-dom";
import { Logo } from "../components/Layout";
import { Alert, Button } from "../components/ui";
import { HOME, useAuth } from "../lib/auth";

const DEMO = [
  { email: "medico@demo.pe", rol: "Médico" },
  { email: "asistente@demo.pe", rol: "Asistente" },
  { email: "paciente@demo.pe", rol: "Paciente" },
  { email: "admin@demo.pe", rol: "Administrador" },
];

export default function Login() {
  const { login } = useAuth();
  const nav = useNavigate();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [show, setShow] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    setLoading(true);
    try {
      const u = await login(email.trim(), password);
      nav(HOME[u.rol], { replace: true });
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="grid min-h-screen lg:grid-cols-2">
      <div className="relative hidden overflow-hidden bg-gradient-to-br from-brand-800 via-brand-900 to-slate-900 p-12 text-white lg:flex lg:flex-col lg:justify-between">
        <div className="absolute -right-24 -top-24 h-96 w-96 rounded-full bg-brand-500/20 blur-3xl" />
        <div className="absolute -bottom-32 left-10 h-96 w-96 rounded-full bg-cyan-300/10 blur-3xl" />
        <Logo light />
        <div className="relative max-w-lg">
          <h1 className="text-4xl font-semibold leading-tight">Informes preliminares de tórax con <span className="text-brand-200">trazabilidad visual</span>.</h1>
          <p className="mt-4 text-brand-100/90">Un modelo Transformer analiza la radiografía, recupera casos similares (RAG) y redacta un borrador en español. Cada oración se vincula a su mapa de calor para que el médico valide, corrija o rechace antes de firmar.</p>
          <ul className="mt-8 space-y-3 text-sm text-brand-50">
            <li className="flex items-center gap-3"><ScanLine className="h-5 w-5 text-brand-200" />BiomedCLIP (ViT-B/16) + Grad-CAM por hallazgo</li>
            <li className="flex items-center gap-3"><Sparkles className="h-5 w-5 text-brand-200" />RAG con casos y conocimiento en pgvector + LLM local</li>
            <li className="flex items-center gap-3"><ShieldCheck className="h-5 w-5 text-brand-200" />Las imágenes nunca salen del servidor (Ley N.° 29733)</li>
          </ul>
        </div>
        <p className="relative text-xs text-brand-100/70">Prototipo académico — Curso Inteligencia Artificial (SIS070), 2026-II. No apto para uso clínico real.</p>
      </div>

      <div className="flex items-center justify-center p-6">
        <div className="w-full max-w-sm">
          <div className="mb-8 lg:hidden"><Logo /></div>
          <h2 className="text-2xl font-semibold text-slate-900">Iniciar sesión</h2>
          <p className="mt-1 text-sm text-slate-500">Ingrese con su cuenta del consultorio.</p>
          <form onSubmit={submit} className="mt-6 space-y-4" noValidate>
            <label className="block">
              <span className="label">Correo electrónico</span>
              <div className="relative">
                <Mail className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-400" aria-hidden />
                <input className="input pl-9" type="email" autoComplete="username" value={email} onChange={(e) => setEmail(e.target.value)} placeholder="nombre@consultorio.pe" required />
              </div>
            </label>
            <label className="block">
              <span className="label">Contraseña</span>
              <div className="relative">
                <Lock className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-400" aria-hidden />
                <input className="input px-9" type={show ? "text" : "password"} autoComplete="current-password" value={password} onChange={(e) => setPassword(e.target.value)} required />
                <button type="button" onClick={() => setShow(!show)} className="absolute right-2 top-2 rounded p-0.5 text-slate-400 hover:text-slate-600" aria-label={show ? "Ocultar contraseña" : "Mostrar contraseña"}>
                  {show ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                </button>
              </div>
            </label>
            {error && <Alert>{error}</Alert>}
            <Button type="submit" className="w-full" size="lg" loading={loading} disabled={!email || !password}>Ingresar</Button>
          </form>
          <div className="mt-8 rounded-lg border border-dashed border-slate-300 bg-white p-3">
            <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">Usuarios de demostración</p>
            <div className="grid grid-cols-2 gap-1.5">
              {DEMO.map((d) => (
                <button key={d.email} type="button" onClick={() => { setEmail(d.email); setPassword(""); }}
                  className="rounded-md border border-slate-200 px-2 py-1.5 text-left text-xs hover:border-brand-300 hover:bg-brand-50">
                  <span className="block font-medium text-slate-700">{d.rol}</span><span className="text-slate-500">{d.email}</span>
                </button>
              ))}
            </div>
            <p className="mt-2 text-[11px] text-slate-500">Las contraseñas se definen en el archivo <code>.env</code> (ver README).</p>
          </div>
          <p className="mt-6 text-center text-xs text-slate-400">Uso exclusivamente académico · Datos ficticios</p>
        </div>
      </div>
    </div>
  );
}
