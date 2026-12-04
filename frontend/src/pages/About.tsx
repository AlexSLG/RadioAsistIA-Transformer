import { AlertTriangle, BookOpen, Database, Layers, Scale, ScanLine, Sparkles } from "lucide-react";
import type { ReactNode } from "react";
import { Card, Disclaimer, PageHeader, Spinner } from "../components/ui";
import { useApi } from "../lib/hooks";

interface Info { info: { model_version?: string; vision_model?: string; vision_architecture?: string; text_embedding_model?: string; llm_model?: string; device?: { device: string; gpu_name: string | null }; config_version?: number; index?: { cases: number; knowledge: number; validated: number }; dataset?: { name: string; license: string; indexed: number; test: number } | null; error?: string } }

const Row = ({ k, v }: { k: string; v: ReactNode }) => <div className="flex justify-between gap-4 border-b border-slate-100 py-2 text-sm last:border-0"><dt className="text-slate-500">{k}</dt><dd className="text-right font-medium text-slate-800">{v}</dd></div>;

export default function About() {
  const { data, loading } = useApi<Info>("/about");
  const i = data?.info;
  return (
    <>
      <PageHeader title="Acerca del modelo" subtitle="Sistema inteligente basado en Transformers y RAG para el apoyo al diagnóstico radiológico mediante informes preliminares con trazabilidad visual." />
      <div className="mb-5"><Disclaimer /></div>
      {loading && !data ? <Spinner /> : (
        <div className="grid gap-5 lg:grid-cols-2">
          <Card title={<span className="flex items-center gap-2"><ScanLine className="h-4 w-4 text-brand-700" />Modelos</span>}>
            <dl>
              <Row k="Versión del sistema" v={i?.model_version ?? "—"} />
              <Row k="Modelo de visión (Transformer)" v={<span className="text-xs">{i?.vision_model}</span>} />
              <Row k="Arquitectura" v={i?.vision_architecture ?? "—"} />
              <Row k="Embeddings de texto (RAG)" v={<span className="text-xs">{i?.text_embedding_model}</span>} />
              <Row k="LLM de redacción (local, Ollama)" v={i?.llm_model ?? "—"} />
              <Row k="Dispositivo" v={`${i?.device?.device?.toUpperCase() ?? "—"}${i?.device?.gpu_name ? ` · ${i.device.gpu_name}` : ""}`} />
              <Row k="Versión de configuración" v={i?.config_version ?? "—"} />
            </dl>
          </Card>
          <Card title={<span className="flex items-center gap-2"><Database className="h-4 w-4 text-brand-700" />Datos y licencias</span>}>
            <dl>
              <Row k="Dataset de referencia" v={i?.dataset?.name ?? "ykumards/open-i"} />
              <Row k="Licencia" v={<span className="text-xs">{i?.dataset?.license ?? "CC BY-ND 4.0"}</span>} />
              <Row k="Casos en el índice RAG" v={i?.index?.cases ?? 0} />
              <Row k="Casos validados por médicos" v={i?.index?.validated ?? 0} />
              <Row k="Conjunto de prueba (no indexado)" v={i?.dataset?.test ?? "—"} />
              <Row k="Fragmentos de conocimiento" v={i?.index?.knowledge ?? 0} />
              <Row k="BiomedCLIP / multilingual-e5-small" v="Licencia MIT" />
              <Row k="Qwen2.5 (LLM)" v="Licencia Apache 2.0 / Qwen" />
            </dl>
          </Card>
          <Card title={<span className="flex items-center gap-2"><Layers className="h-4 w-4 text-brand-700" />Cómo funciona</span>}>
            <ol className="list-decimal space-y-2 pl-5 text-sm text-slate-700">
              <li><strong>Clasificación zero-shot:</strong> BiomedCLIP compara la radiografía con descripciones en texto de cada hallazgo y su negación.</li>
              <li><strong>Votos RAG:</strong> se recuperan los casos más parecidos del índice (pgvector) y se cuenta qué hallazgos presentan.</li>
              <li><strong>Puntaje combinado</strong> con umbrales por hallazgo → presente / dudoso / ausente.</li>
              <li><strong>Mapas de calor:</strong> Grad-CAM sobre el ViT, limitado a la región torácica, y una caja derivada del mapa.</li>
              <li><strong>Informe:</strong> un LLM local redacta una oración por hallazgo con el conocimiento recuperado; si no responde, se usan plantillas.</li>
              <li><strong>Validación médica:</strong> cada oración se acepta, edita o rechaza; solo el informe firmado llega al paciente.</li>
            </ol>
          </Card>
          <Card title={<span className="flex items-center gap-2"><AlertTriangle className="h-4 w-4 text-amber-600" />Limitaciones</span>}>
            <ul className="list-disc space-y-1.5 pl-5 text-sm text-slate-700">
              <li>No se entrenó ni ajustó ningún modelo: el desempeño es el de modelos preentrenados + recuperación.</li>
              <li>El índice usa informes en inglés de un solo hospital (Indiana, EE. UU.); puede no representar a la población local.</li>
              <li>Hallazgos raros (neumotórax, edema) tienen pocos ejemplos y su detección es poco fiable.</li>
              <li>Los mapas de calor muestran en qué zonas se apoyó el modelo; no son segmentaciones de la lesión.</li>
              <li>Solo radiografías frontales PNG/JPG; DICOM y proyección lateral no están soportados.</li>
            </ul>
          </Card>
          <Card title={<span className="flex items-center gap-2"><Scale className="h-4 w-4 text-brand-700" />Aviso ético y legal</span>} className="lg:col-span-2">
            <p className="text-sm leading-relaxed text-slate-700">RadioAsist IA es un <strong>prototipo académico</strong> (curso Inteligencia Artificial SIS070, 2026-II) que <strong>apoya</strong> al médico y <strong>no diagnostica de forma autónoma</strong>. Todo resultado es preliminar y requiere validación y firma del médico. Las imágenes se procesan solo dentro del servidor del consultorio, sin APIs externas de IA, en línea con la Ley N.° 29733 de Protección de Datos Personales del Perú. Los pacientes y usuarios de la demostración son ficticios.</p>
            <p className="mt-3 flex items-center gap-2 text-xs text-slate-500"><BookOpen className="h-4 w-4" />Fuentes del conocimiento: Glosario de la Sociedad Fleischner (Hansell et al., 2008), Radiopaedia, MedlinePlus en español y guías citadas en cada documento.<Sparkles className="h-4 w-4" /></p>
          </Card>
        </div>
      )}
    </>
  );
}
