const TZ = "America/Lima";

const DATE_ONLY = /^\d{4}-\d{2}-\d{2}$/;
/** Fechas "YYYY-MM-DD" (p. ej. nacimiento) son fechas de calendario: se muestran sin conversión de zona horaria. */
export const fmtDate = (iso?: string | null) =>
  iso ? new Date(iso).toLocaleDateString("es-PE", { timeZone: DATE_ONLY.test(iso) ? "UTC" : TZ, day: "2-digit", month: "short", year: "numeric" }) : "—";
/** "viernes, 4 de diciembre de 2026" -> "Viernes, 4 de diciembre de 2026" (CSS capitalize pondría "De"). */
export const capFirst = (s: string) => (s ? s.charAt(0).toUpperCase() + s.slice(1) : s);
export const fmtDateTime = (iso?: string | null) =>
  iso ? new Date(iso).toLocaleString("es-PE", { timeZone: TZ, day: "2-digit", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" }) : "—";
export const fmtTime = (iso?: string | null) =>
  iso ? new Date(iso).toLocaleTimeString("es-PE", { timeZone: TZ, hour: "2-digit", minute: "2-digit" }) : "—";
export const fmtLongDay = (d: Date = new Date()) =>
  capFirst(d.toLocaleDateString("es-PE", { timeZone: TZ, weekday: "long", day: "numeric", month: "long", year: "numeric" }));
export const pct = (p?: number | null) => (p == null ? "—" : `${Math.round(p * 100)} %`);
export const ms = (v?: number) => (v == null ? "—" : v >= 1000 ? `${(v / 1000).toFixed(1)} s` : `${v} ms`);

/** Fecha local de Lima en formato YYYY-MM-DD */
export function limaToday(offsetDays = 0): string {
  const d = new Date(Date.now() + offsetDays * 86400000);
  return d.toLocaleDateString("en-CA", { timeZone: TZ });
}

export const ROLE_LABEL: Record<string, string> = {
  medico: "Médico", asistente: "Asistente clínico", paciente: "Paciente", admin: "Administrador",
};
export const APPT_LABEL: Record<string, string> = {
  programada: "Programada", en_espera: "En espera", atendida: "Atendida", cancelada: "Cancelada",
};
export const STUDY_LABEL: Record<string, string> = { pendiente: "Pendiente", analizado: "Analizado", firmado: "Firmado" };
export const STATUS_LABEL: Record<string, string> = { presente: "Presente", dudoso: "Dudoso", ausente: "Ausente" };
export const SECTION_LABEL: Record<string, string> = { tecnica: "Técnica", hallazgos: "Hallazgos", impresion: "Impresión" };
export const DISCLAIMER = "Informe preliminar generado por IA. Requiere validación y firma del médico.";
