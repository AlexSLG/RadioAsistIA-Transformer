import type { Appointment } from "../lib/types";
import { APPT_LABEL, capFirst, fmtTime, limaToday } from "../lib/format";
import { cx } from "./ui";

const TZ = "America/Lima";
const START_H = 7;
const END_H = 20;
const SLOT_PX = 26; // alto de 15 minutos
const HOURS = Array.from({ length: END_H - START_H }, (_, i) => START_H + i);

export const STATE_STYLE: Record<string, string> = {
  programada: "border-sky-500 bg-sky-50 text-sky-900",
  en_espera: "border-amber-500 bg-amber-50 text-amber-900",
  atendida: "border-emerald-500 bg-emerald-50 text-emerald-900",
  cancelada: "border-slate-400 bg-slate-100 text-slate-500 line-through",
};
const DOT: Record<string, string> = { programada: "bg-sky-500", en_espera: "bg-amber-500", atendida: "bg-emerald-500", cancelada: "bg-slate-400" };

/** Fecha YYYY-MM-DD y minutos desde medianoche, en hora de Lima. */
function limaParts(iso: string): { day: string; minutes: number } {
  const d = new Date(iso);
  const day = d.toLocaleDateString("en-CA", { timeZone: TZ });
  const [h, m] = d.toLocaleTimeString("en-GB", { timeZone: TZ, hour: "2-digit", minute: "2-digit", hour12: false }).split(":").map(Number);
  return { day, minutes: h * 60 + m };
}

export function addDays(date: string, n: number): string {
  const d = new Date(`${date}T12:00:00Z`);
  d.setUTCDate(d.getUTCDate() + n);
  return d.toISOString().slice(0, 10);
}

/** Lunes de la semana que contiene la fecha. */
export function weekStart(date: string): string {
  const dow = new Date(`${date}T12:00:00Z`).getUTCDay(); // 0 = domingo
  return addDays(date, -((dow + 6) % 7));
}

export function Legend() {
  return (
    <div className="flex flex-wrap items-center gap-3 text-xs text-slate-600">
      {Object.entries(APPT_LABEL).map(([k, v]) => (
        <span key={k} className="inline-flex items-center gap-1.5"><span className={cx("h-2.5 w-2.5 rounded-sm", DOT[k])} />{v}</span>
      ))}
    </div>
  );
}

/** Rejilla horaria (07:00-20:00) para 1 día o 7 días; cada cita se ubica por hora y dura duracion_min. */
export default function CalendarView({ days, items, onSelect, selectedId }: {
  days: string[]; items: Appointment[]; onSelect: (a: Appointment) => void; selectedId?: number | null;
}) {
  const today = limaToday();
  const byDay: Record<string, (Appointment & { _m: number })[]> = Object.fromEntries(days.map((d) => [d, []]));
  for (const a of items) {
    const p = limaParts(a.fecha_hora);
    if (byDay[p.day]) byDay[p.day].push({ ...a, _m: p.minutes });
  }
  const height = (END_H - START_H) * 4 * SLOT_PX;
  const single = days.length === 1;
  return (
    <div className="overflow-x-auto">
      <div className={cx("grid", single ? "min-w-[420px]" : "min-w-[880px]")} style={{ gridTemplateColumns: `56px repeat(${days.length}, minmax(0, 1fr))` }}>
        <div className="sticky top-0 z-10 border-b border-slate-200 bg-white" />
        {days.map((d) => {
          const dt = new Date(`${d}T12:00:00Z`);
          const isToday = d === today;
          return (
            <div key={d} className={cx("sticky top-0 z-10 border-b border-l border-slate-200 bg-white px-2 py-2 text-center", isToday && "bg-brand-50")}>
              <p className="text-[11px] font-medium uppercase tracking-wide text-slate-500">{capFirst(dt.toLocaleDateString("es-PE", { weekday: single ? "long" : "short", timeZone: "UTC" }))}</p>
              <p className={cx("text-sm font-semibold", isToday ? "text-brand-700" : "text-slate-800")}>{dt.toLocaleDateString("es-PE", { day: "numeric", month: "short", timeZone: "UTC" })}
                <span className="ml-1 text-xs font-normal text-slate-400">({byDay[d].length})</span></p>
            </div>
          );
        })}
        <div className="relative" style={{ height }}>
          {HOURS.map((h) => (
            <div key={h} className="absolute right-1.5 -translate-y-1/2 text-[11px] tabular-nums text-slate-400" style={{ top: (h - START_H) * 4 * SLOT_PX }}>
              {h > START_H ? `${String(h).padStart(2, "0")}:00` : ""}
            </div>
          ))}
        </div>
        {days.map((d) => (
          <div key={d} className={cx("relative border-l border-slate-200", d === today && "bg-brand-50/30")} style={{ height }}>
            {HOURS.map((h) => (
              <div key={h} className="absolute inset-x-0 border-t border-slate-100" style={{ top: (h - START_H) * 4 * SLOT_PX }}>
                <div className="border-t border-dashed border-slate-50" style={{ marginTop: 2 * SLOT_PX }} />
              </div>
            ))}
            {byDay[d].map((a) => {
              const top = Math.max(((a._m - START_H * 60) / 15) * SLOT_PX, 0);
              const h = Math.max(((a.duracion_min ?? 20) / 15) * SLOT_PX - 3, SLOT_PX * 1.2);
              return (
                <button key={a.id} type="button" onClick={() => onSelect(a)} style={{ top, height: h }}
                  title={`${fmtTime(a.fecha_hora)} · ${a.paciente} · ${a.motivo} (${APPT_LABEL[a.estado]})`}
                  className={cx("absolute inset-x-1 overflow-hidden rounded-md border-l-4 px-1.5 py-0.5 text-left text-[11px] leading-tight shadow-sm transition hover:z-20 hover:shadow-md",
                    STATE_STYLE[a.estado] ?? STATE_STYLE.programada, selectedId === a.id && "ring-2 ring-brand-600")}>
                  <span className="font-semibold tabular-nums">{fmtTime(a.fecha_hora)}</span>{" "}
                  <span className="font-medium">{a.paciente}</span>
                  {single && <span className="block truncate opacity-80">{a.motivo} · {a.medico}</span>}
                </button>
              );
            })}
          </div>
        ))}
      </div>
    </div>
  );
}
