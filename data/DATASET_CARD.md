# DATASET_CARD — Subconjunto usado por RadioAsist IA

Generado automáticamente por `indexer` el 2026-12-04 05:05.

## Fuente
- **Dataset (Hugging Face):** [`ykumards/open-i`](https://huggingface.co/datasets/ykumards/open-i)
- **Origen:** Indiana University Chest X-ray Collection, distribuida por OpenI (U.S. National Library of Medicine).
  Radiografías de tórax con informe radiológico en inglés (secciones *findings* e *impression*) y etiquetas MeSH.
- **Licencia:** CC BY-ND 4.0 (Indiana University Chest X-ray Collection / OpenI, NLM). Uso **exclusivamente académico**, sin redistribución
  de imágenes modificadas fuera del proyecto.
- **Datos personales:** el dataset está desidentificado por la fuente. No se usan datos de pacientes reales del consultorio.

## Cómo se obtuvo (sin descargar el dataset completo)
- Lectura en *streaming* de los parquet del repositorio con `HfFileSystem` + `pyarrow`, pidiendo solo las columnas
  necesarias (`uid`, `MeSH`, `Problems`, `findings`, `impression`, `img_frontal`). **No** se descargan las radiografías laterales.
- Solo proyección **frontal**. Imágenes redimensionadas a 384 px (índice) y 512 px (prueba/demo), en escala de grises.
- Se descartan estudios sin indexación (`No Indexing`) o sin texto de informe.
- Etiquetas de RadioAsist derivadas de `Problems`/`MeSH` con los términos de `ai-service/config/findings.yaml` (`dataset_terms`).

## Separación índice / prueba (sin fuga de datos)
- Partición determinista por hash MD5 de `semilla:uid` (semilla 42). Un estudio está **o** en el índice **o** en prueba.
- Limitación: Open-I no publica identificador de paciente, por lo que no se puede garantizar separación a nivel de paciente.

## Conteos
| Conjunto | Nº de estudios |
|---|---|
| Índice RAG (`rag_cases`, origen dataset) | 2500 |
| Prueba (no indexado, `/data/ai/test_manifest.jsonl`) | 400 |
| Descartados al leer | 222 |
| Demo (`demo_images/`) | 10 |
| Fragmentos de conocimiento (`rag_knowledge`) | 32 |

### Etiquetas en el índice
| Hallazgo | Casos |
|---|---|
| Sin hallazgos patológicos (`normal`) | 933 |
| Cardiomegalia (`cardiomegalia`) | 216 |
| Atelectasia (`atelectasia`) | 210 |
| Consolidación / neumonía (`consolidacion_neumonia`) | 125 |
| Derrame pleural (`derrame_pleural`) | 95 |
| Nódulo / masa pulmonar (`nodulo_masa`) | 86 |
| Edema pulmonar (`edema`) | 55 |
| Neumotórax (`neumotorax`) | 13 |

### Etiquetas en prueba
| Hallazgo | Casos |
|---|---|
| Sin hallazgos patológicos (`normal`) | 147 |
| Cardiomegalia (`cardiomegalia`) | 35 |
| Atelectasia (`atelectasia`) | 34 |
| Consolidación / neumonía (`consolidacion_neumonia`) | 22 |
| Derrame pleural (`derrame_pleural`) | 13 |
| Nódulo / masa pulmonar (`nodulo_masa`) | 12 |
| Edema pulmonar (`edema`) | 9 |
| Neumotórax (`neumotorax`) | 3 |

## Uso en disco aproximado
Índice + prueba ≈ 78.6 MB de JPEG en el volumen `images`.
