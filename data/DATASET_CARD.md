# DATASET_CARD — Datos usados por RadioAsist IA

Generado automáticamente por `indexer` el 2026-12-11 04:23.

## Fuente
- **Dataset (Hugging Face):** [`ykumards/open-i`](https://huggingface.co/datasets/ykumards/open-i)
- **Origen:** Indiana University Chest X-ray Collection, distribuida por OpenI (U.S. National Library of Medicine).
  Radiografías de tórax con informe en inglés (*findings*, *impression*, *indication*) y etiquetas MeSH/Problems.
- **Licencia:** CC BY-ND 4.0 (Indiana University Chest X-ray Collection / OpenI, NLM). Uso académico; las imágenes no deben redistribuirse modificadas fuera del proyecto.
- **Datos personales:** desidentificado por la fuente. No incluye sexo, edad ni identificador de paciente como campos.

## Cómo se obtuvo (sin descargar el dataset completo)
- Lectura en *streaming* de los parquet con `HfFileSystem` + `pyarrow`, solo con las columnas necesarias
  (sin radiografías laterales). Se usan **todos** los estudios frontales válidos.
- Se descartan estudios sin indexación (`No Indexing`), sin imagen frontal o sin texto de informe.
- Etiquetas de RadioAsist (8 hallazgos, multietiqueta) derivadas de `Problems`/`MeSH` con los términos de
  `ai-service/config/findings.yaml` (`dataset_terms`). Son **etiquetas débiles** (no hay lectura dedicada).

## Partición (semilla 42, fija en `data/splits.json`)
| Partición | Estudios | Uso |
|---|---|---|
| Entrenamiento | 2703 | entrena el *linear probe* y **es el índice RAG** |
| Validación | 477 | early stopping, umbrales por hallazgo y pesos del ensamble (~15 %, estratificada) |
| Prueba | 400 | solo evaluación final (`make eval`); **los mismos 400 de la línea base** |
| Descartados | 271 | sin indexación, sin imagen frontal o sin texto |

Sin fuga de datos: un estudio pertenece a una sola partición; ni validación ni prueba están en el índice RAG.
Limitación: Open-I no publica identificador de paciente, por lo que la separación es por estudio, no por paciente.

## Hallazgos por partición
| Hallazgo | Entrenamiento | Validación | Prueba | Total |
|---|---|---|---|---|
| Sin hallazgos patológicos (`normal`) | 997 | 176 | 147 | 1320 |
| Cardiomegalia (`cardiomegalia`) | 241 | 43 | 35 | 319 |
| Derrame pleural (`derrame_pleural`) | 106 | 19 | 13 | 138 |
| Consolidación / neumonía (`consolidacion_neumonia`) | 138 | 27 | 22 | 187 |
| Neumotórax (`neumotorax`) | 16 | 3 | 3 | 22 |
| Atelectasia (`atelectasia`) | 224 | 37 | 34 | 295 |
| Nódulo / masa pulmonar (`nodulo_masa`) | 86 | 16 | 12 | 114 |
| Edema pulmonar (`edema`) | 68 | 12 | 9 | 89 |

Un estudio puede tener varios hallazgos; los estudios con otras anomalías no cubiertas no tienen ninguna de las 8 etiquetas.

## Otros
- Demo (`demo_images/`): 10 radiografías del conjunto de **prueba**.
- Fragmentos de conocimiento (`rag_knowledge`): 32.
- Embeddings en caché: `/data/ai/embeddings/{train,val,test}.npz` (BiomedCLIP congelado, 512-d).
