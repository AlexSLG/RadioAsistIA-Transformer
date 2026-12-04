# ROADMAP — RadioAsist IA

Funcionalidades marcadas como **[F] (futuro)** en el alcance del prototipo. No están implementadas; el modelo de datos
y la estructura del código ya dejan el punto de extensión indicado en cada caso.

## Médico

| Funcionalidad | Punto de partida en el prototipo |
|---|---|
| Comparar con una radiografía previa del mismo paciente (vista lado a lado y cambios por hallazgo) | `studies` ya agrupa los estudios por `patient_id`; `ai_analyses` guarda hallazgos y mapas de cada estudio. |
| Exportar el informe firmado a PDF con firma | `reports.texto_final`, `firmado_en` y datos del médico (`colegiatura`) ya se guardan al firmar. |
| Alerta de hallazgo urgente (neumotórax) | `findings.yaml` marca `urgent: true` y el ai-service devuelve `urgent` por hallazgo; falta la notificación. |
| Asistente conversacional RAG con citas | `rag_knowledge` + `rag_cases` y el cliente de Ollama (`chat_text`) ya existen. |
| Recetas y plantillas de indicaciones | `encounters.indicaciones` (texto) como base; faltaría una tabla de plantillas. |
| Agenda semanal | El endpoint de citas ya filtra por rango de fechas. |

## Asistente

| Funcionalidad | Punto de partida |
|---|---|
| Calendario semanal arrastrable | `appointments.fecha_hora` y `duracion_min`. |
| Confirmación y recordatorios de citas | Estados de cita; faltan canal de envío (correo/SMS) y tareas programadas. |
| Check-in de llegada | Estado `en_espera` ya existe. |
| Consentimiento informado digital | Faltaría una tabla `consents` enlazada a `patients` y `studies`. |
| Carga de DICOM | `StorageService` y `sanitize_image` centralizan la entrada de imágenes (hoy PNG/JPG). |

## Paciente

| Funcionalidad | Punto de partida |
|---|---|
| Descargar el informe en PDF | Igual que la exportación del médico (solo informes firmados). |
| Solicitar cita | Endpoint de citas con estado `programada`; faltaría un estado "solicitada" y su aprobación. |
| Notificaciones (informe firmado, cita próxima) | La bitácora de auditoría ya registra `informe_firmado`. |

## Administrador

| Funcionalidad | Punto de partida |
|---|---|
| Versionado del índice RAG con rollback | `model_config` ya es versionado; `rag_cases` guarda `source`/`origin` para separar casos del dataset y validados. |
| Configuración del consultorio (nombre, logo, horarios) | Faltaría una tabla `settings`. |
| Respaldos programados de BD e imágenes | Datos en volúmenes / carpetas `.docker-data`; falta el job de respaldo. |
| Métricas de deriva (drift) del modelo | `ai_analyses` guarda probabilidades por estudio y `feedback-stats` las decisiones del médico. |
| Almacenamiento en MinIO / S3 | `StorageService` abstrae el almacenamiento local. |

## Mejoras técnicas sugeridas

- Ajuste fino ligero (linear probe) de BiomedCLIP con más datos etiquetados, o un clasificador sobre los embeddings.
- Dataset con cajas delimitadoras (NIH ChestX-ray14 BBox, VinDr-CXR) para medir IoU de los mapas.
- Separación índice/prueba a nivel de paciente con un dataset que publique el identificador.
- LLM más grande en GPU (7B o más) y evaluación clínica cualitativa del informe por médicos.
