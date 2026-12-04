import { Layers, Maximize, Minus, Plus, ScanEye } from "lucide-react";
import { useEffect, useRef, useState, type PointerEvent } from "react";
import { useAuthImage } from "../lib/hooks";
import { cx } from "./ui";

interface Props {
  imagePath: string;
  overlayPath?: string | null;
  box?: number[] | null;
  label?: string | null;
  tone?: "red" | "amber" | "brand";
  opacity: number;
  onOpacity: (v: number) => void;
  heightClass?: string;
  hint?: string;
}

/** Visor de radiografía con zoom (rueda / botones), paneo (arrastrar) y superposición del mapa de calor y su caja. */
export default function XrayViewer({ imagePath, overlayPath, box, label, tone = "brand", opacity, onOpacity, heightClass = "h-[64vh] min-h-[420px]", hint }: Props) {
  const base = useAuthImage(imagePath);
  const overlay = useAuthImage(overlayPath);
  const [scale, setScale] = useState(1);
  const [pos, setPos] = useState({ x: 0, y: 0 });
  const [drag, setDrag] = useState<{ x: number; y: number; px: number; py: number } | null>(null);
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    // Zoom con Ctrl/⌘ + rueda; la rueda sola desplaza la página (si no, el visor "atrapa" el scroll).
    const onWheel = (e: WheelEvent) => {
      if (!e.ctrlKey && !e.metaKey) return;
      e.preventDefault();
      setScale((s) => Math.min(6, Math.max(1, s * (e.deltaY < 0 ? 1.12 : 1 / 1.12))));
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, []);
  useEffect(() => { if (scale === 1) setPos({ x: 0, y: 0 }); }, [scale]);

  const down = (e: PointerEvent) => { if (scale > 1) { (e.target as Element).setPointerCapture?.(e.pointerId); setDrag({ x: e.clientX, y: e.clientY, px: pos.x, py: pos.y }); } };
  const move = (e: PointerEvent) => { if (drag) setPos({ x: drag.px + (e.clientX - drag.x), y: drag.py + (e.clientY - drag.y) }); };
  const up = () => setDrag(null);

  const boxColor = { red: "border-red-400 shadow-[0_0_0_9999px_rgba(0,0,0,0.0)]", amber: "border-amber-300", brand: "border-cyan-300" }[tone];

  return (
    <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-950">
      <div ref={ref} className={cx("relative select-none overflow-hidden", heightClass, scale > 1 ? (drag ? "cursor-grabbing" : "cursor-grab") : "cursor-zoom-in")}
        onPointerDown={down} onPointerMove={move} onPointerUp={up} onPointerLeave={up}
        onDoubleClick={() => setScale((s) => (s > 1 ? 1 : 2))} aria-label="Visor de radiografía">
        {!base.url && !base.failed && <div className="absolute inset-0 flex items-center justify-center text-sm text-slate-400">Cargando imagen...</div>}
        {base.failed && <div className="absolute inset-0 flex items-center justify-center text-sm text-red-300">No se pudo cargar la imagen</div>}
        {base.url && (
          <div className="absolute inset-0 flex items-center justify-center p-2"
            style={{ transform: `translate(${pos.x}px, ${pos.y}px) scale(${scale})`, transition: drag ? "none" : "transform .15s ease-out" }}>
            <div className="relative inline-block max-h-full">
              <img src={base.url} alt="Radiografía de tórax" draggable={false} className="block max-h-[calc(64vh-1rem)] max-w-full object-contain" style={{ maxHeight: "calc(100% - 0px)" }} />
              {overlay.url && overlayPath && (
                <img key={overlayPath} src={overlay.url} alt={`Mapa de calor: ${label ?? ""}`} draggable={false}
                  className="pointer-events-none absolute inset-0 h-full w-full animate-fadein transition-opacity duration-300" style={{ opacity }} />
              )}
              {box && overlayPath && (
                <div key={`box-${overlayPath}`} className={cx("pointer-events-none absolute animate-fadein rounded-sm border-2 border-dashed", boxColor)}
                  style={{ left: `${box[0] * 100}%`, top: `${box[1] * 100}%`, width: `${(box[2] - box[0]) * 100}%`, height: `${(box[3] - box[1]) * 100}%` }} />
              )}
            </div>
          </div>
        )}
        {label && overlayPath && (
          <div className="absolute left-3 top-3 flex items-center gap-1.5 rounded-full bg-slate-900/80 px-3 py-1 text-xs font-medium text-white ring-1 ring-white/10 animate-fadein">
            <ScanEye className="h-3.5 w-3.5 text-cyan-300" aria-hidden />{label}
          </div>
        )}
        {!overlayPath && hint && base.url && (
          <div className="absolute left-3 top-3 rounded-full bg-slate-900/70 px-3 py-1 text-xs text-slate-300">{hint}</div>
        )}
      </div>
      <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-800 bg-slate-900 px-3 py-2 text-slate-300">
        <div className="flex items-center gap-1">
          <button className="rounded p-1.5 hover:bg-slate-800" onClick={() => setScale((s) => Math.max(1, s / 1.25))} aria-label="Alejar"><Minus className="h-4 w-4" /></button>
          <span className="w-12 text-center text-xs tabular-nums" title="Ctrl + rueda o doble clic para acercar">{Math.round(scale * 100)} %</span>
          <button className="rounded p-1.5 hover:bg-slate-800" onClick={() => setScale((s) => Math.min(6, s * 1.25))} aria-label="Acercar"><Plus className="h-4 w-4" /></button>
          <button className="ml-1 rounded p-1.5 hover:bg-slate-800" onClick={() => { setScale(1); setPos({ x: 0, y: 0 }); }} aria-label="Restablecer vista" title="Restablecer vista"><Maximize className="h-4 w-4" /></button>
          <span className="ml-2 hidden text-[11px] text-slate-500 lg:inline">Ctrl + rueda: zoom · arrastrar: mover</span>
        </div>
        <label className="flex items-center gap-2 text-xs">
          <Layers className="h-4 w-4" aria-hidden />Opacidad del mapa
          <input type="range" min={0} max={1} step={0.05} value={opacity} onChange={(e) => onOpacity(Number(e.target.value))} className="w-28 accent-cyan-400" aria-label="Opacidad del mapa de calor" />
          <span className="w-9 tabular-nums">{Math.round(opacity * 100)}%</span>
        </label>
      </div>
    </div>
  );
}
