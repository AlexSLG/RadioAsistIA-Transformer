# ROADMAP — RadioAsist IA

Estado de las funcionalidades por rol. **[✓ S3]** = implementado en el Sprint 3; **[F]** = futuro (no implementado),
con el punto de extensión que ya deja el código.

## Implementado en el Sprint 3

| Funcionalidad | Dónde |
|---|---|
| Partición formal entrenamiento/índice · validación · prueba sin fuga | `ai-service/indexer/splits.py`, `data/splits.json`, `data/DATASET_CARD.md` |
| Linear probe (A lineal, B MLP) sobre BiomedCLIP congelado, con early stopping y TensorBoard | `ai-service/scripts/train_probe.py`, `config/probe.yaml`, `models/probe_v1.pt` |
| Fusión zero-shot + votos RAG + probe con pesos elegidos en validación y 4 modos en el panel del Administrador | `scripts/fit_fusion.py`, `PUT /api/admin/model/mode` |
| Evaluación comparativa con IC bootstrap, errores por clase, sesgo por sexo, E2 con y sin RAG | `scripts/evaluate.py`, `reports/metrics.md` |
| Validación de mapas con cajas NIH ChestX-ray14 (IoU, pointing game) | `scripts/heatmap_iou.py`, `reports/heatmap_iou.md` |
| PDF del informe firmado (médico y paciente) con mapas de las oraciones aceptadas | `backend/app/pdf.py` |
| Triaje URGENTE (hallazgos configurables) y orden por prioridad | `services.triage_study`, panel IA |
| Comparación con el estudio previo (nuevo / persiste / resuelto) | `GET /api/studies/{id}/prior`, `PriorComparison.tsx` |
| Calendario semanal y diario | `CalendarView.tsx`, `asistente/Agenda.tsx` |
| Asistente de consulta RAG con citas | `ai-service/app/report/chat.py`, `ChatAssistant.tsx` |
| Notificaciones (informe firmado, cita atendida) | `routers/notifications.py`, `NotificationBell.tsx` |
| Acceso público temporal con Cloudflare Tunnel y límite de intentos de login | perfil `public`, `auth_users.py` |

## Médico

| Funcionalidad | Punto de partida en el prototipo |
|---|---|
| [F] Firma digital con certificado (no solo firma visual en el PDF) | `pdf.build_pdf` genera el documento; faltaría firmarlo con PAdES. |
| [F] Recetas y plantillas de indicaciones | `encounters.indicaciones` (texto); faltaría una tabla de plantillas. |
| [F] Seguimiento cuantitativo entre estudios (tamaño del derrame, índice cardiotorácico) | La comparación previa ya alinea hallazgos y mapas. |

## Asistente

| Funcionalidad | Punto de partida |
|---|---|
| [F] Arrastrar y soltar citas en el calendario | `CalendarView` ya calcula la posición por hora; falta el arrastre y el `PATCH` de `fecha_hora`. |
| [F] Confirmación y recordatorios por correo/SMS | Las notificaciones internas ya existen; falta el canal externo y tareas programadas. |
| [F] Consentimiento informado digital | Tabla `consents` enlazada a `patients` y `studies`. |
| [F] Carga de DICOM | `StorageService` y `sanitize_image` centralizan la entrada (hoy PNG/JPG). |

## Paciente

| Funcionalidad | Punto de partida |
|---|---|
| [F] Solicitar cita | Faltaría un estado "solicitada" y su aprobación por el asistente. |
| [F] Notificación de cita próxima | Tabla `notifications`; falta una tarea programada. |

## Administrador

| Funcionalidad | Punto de partida |
|---|---|
| [F] Reentrenar el probe desde el panel con los casos validados | `train_probe.py` + `fit_fusion.py` ya corren en minutos en CPU. |
| [F] Versionado del índice RAG con rollback | `model_config` es versionado; `rag_cases` guarda `source`/`origin`. |
| [F] Métricas de deriva del modelo | `ai_analyses` guarda probabilidades y modo; `feedback-stats` las decisiones del médico. |
| [F] Respaldos programados y almacenamiento S3/MinIO | `StorageService` abstrae el almacenamiento. |

## Mejoras técnicas sugeridas

- Más datos etiquetados (CheXpert, MIMIC-CXR con acuerdo de uso) para el probe; separación a nivel de paciente.
- Ajuste fino parcial (LoRA) del ViT en GPU y comparación con el probe.
- Mapas de atención validados con un dataset del mismo dominio (VinDr-CXR) y métricas de localización más finas.
- LLM más grande en GPU y evaluación cualitativa de los informes por médicos.
