# RadioAsist IA

Prototipo académico de **apoyo al informe preliminar de radiografías de tórax** para un consultorio pequeño.
Combina un **Transformer de visión-lenguaje médico (BiomedCLIP)** con **RAG** (casos similares + conocimiento
radiológico en pgvector) y un **LLM local (Ollama)** para redactar un borrador en español en el que **cada oración
está vinculada a su hallazgo, a su mapa de calor y a sus fuentes**. El médico acepta, edita o rechaza cada oración y
firma; recién entonces el paciente puede ver el informe.

> **Aviso:** prototipo de uso exclusivamente académico. **No es un dispositivo médico**, no está validado
> clínicamente y no debe usarse para diagnosticar. Todo resultado es un borrador preliminar que requiere la revisión y
> la firma de un médico. Los pacientes, citas y usuarios del sistema son **ficticios**.

---

## Contenido

1. [Arquitectura](#arquitectura)
2. [Requisitos](#requisitos)
3. [Puesta en marcha — PC del equipo (CPU)](#puesta-en-marcha--pc-del-equipo-cpu)
4. [Puesta en marcha — PC del laboratorio (RTX 5070)](#puesta-en-marcha--pc-del-laboratorio-rtx-5070)
   - [Despliegue en la PC del laboratorio (Ubuntu + GPU)](#despliegue-en-la-pc-del-laboratorio-ubuntu--gpu)
5. [Usuarios demo](#usuarios-demo)
6. [Guion de demostración](#guion-de-demostración)
7. [Evaluación](#evaluación)
8. [Pruebas](#pruebas)
9. [Cómo funciona el pipeline de IA](#cómo-funciona-el-pipeline-de-ia)
10. [Estructura del repositorio](#estructura-del-repositorio)
11. [Limitaciones y problemas conocidos](#limitaciones-y-problemas-conocidos)
12. [Aviso ético y de datos](#aviso-ético-y-de-datos)

---

## Arquitectura

```mermaid
flowchart LR
    U["Navegador<br/>Médico · Asistente · Paciente · Admin"] -->|HTTP :8088| FE["frontend<br/>React + Vite + Tailwind<br/>(nginx)"]
    FE -->|/api| BE["backend<br/>FastAPI · JWT · bcrypt · RBAC · auditoría"]
    BE -->|SQLAlchemy| DB[("PostgreSQL 16 + pgvector<br/>historia clínica · rag_cases · rag_knowledge")]
    BE -->|HTTP interno| AI["ai-service<br/>BiomedCLIP · kNN-RAG · Grad-CAM<br/>e5-small · plantillas"]
    AI -->|pgvector| DB
    AI -->|HTTP interno :11434<br/>no publicado| OL["ollama<br/>qwen2.5 (1.5B CPU / 7B GPU)"]
    INIT["ollama-init<br/>descarga LLM_MODEL"] --> OL
    IDX["indexer (perfil tools)<br/>subconjunto HF Open-I"] -->|embeddings| DB
    BE --- VOL[("volumen /data/images<br/>StorageService")]
    AI --- VOL
```

| Servicio | Puerto en el anfitrión | Función |
|---|---|---|
| `frontend` | `8088` | SPA en español servida por nginx; solo habla con el backend (`/api`). |
| `backend` | `8010` | API REST, autenticación, RBAC en cada endpoint, auditoría, historia clínica, archivos protegidos. |
| `ai-service` | `8011` | Análisis: hallazgos, mapas de calor, casos similares, informe (LLM o plantilla), explicación al paciente. |
| `db` | `5440` (solo 127.0.0.1) | PostgreSQL 16 con pgvector (índices HNSW). |
| `ollama` | **no publicado** | LLM local. Para depurar: `docker-compose.debug.yml` lo publica en `127.0.0.1:11435`. |
| `ollama-init` | — | Hace `ollama pull ${LLM_MODEL}` si el modelo no está en el volumen. |
| `indexer` | — | Perfil `tools`: llena el índice RAG desde Hugging Face y prepara `demo_images/`. |

Todos los servicios tienen `healthcheck` y `depends_on: condition: service_healthy`.

---

## Requisitos

| | PC del equipo (CPU) | PC del laboratorio (GPU) |
|---|---|---|
| Docker | Docker Desktop (WSL2) o Docker Engine + Compose v2 | Igual + soporte GPU (ver abajo) |
| RAM para Docker | **8 GB mínimo** (probado con 7,4 GB asignados a WSL2), 16 GB recomendado | 16 GB o más |
| GPU | — | NVIDIA RTX 5070 (Blackwell, sm_120), 12 GB VRAM |
| Disco | ~20 GB libres (imágenes Docker ≈ 12 GB, modelos ≈ 2,5 GB, datos ≈ 0,1 GB) | ~30 GB (LLM 7B ≈ 4,7 GB, imagen cu128 más grande) |
| Internet | Solo la primera vez (imágenes Docker, pesos de los modelos, subconjunto del dataset) | Igual |

Tiempos medidos en la PC del equipo (CPU, sin GPU): análisis completo **≈ 15–45 s** por radiografía
(visión ~0,3 s, mapas ~1,5 s, LLM 1.5B 10–40 s). La primera carga del ai-service tarda varios minutos porque descarga los modelos.

### Dónde se guardan los datos

Por defecto Compose usa volúmenes con nombre. Si el disco del sistema está lleno, en `.env` puede apuntarlos a otra
unidad con carpetas locales (así está configurada la PC del equipo, en `D:`):

```env
IMAGES_DATA=./.docker-data/images
AI_DATA=./.docker-data/ai_data
HF_CACHE=./.docker-data/hf_cache
OLLAMA_MODELS=./.docker-data/ollama
```

---

## Puesta en marcha — PC del equipo (CPU)

Con `make` (Linux, macOS o Git Bash con make):

```bash
make env                    # crea .env desde .env.example con JWT_SECRET y clave de BD aleatorios
make up                     # construye y levanta todo (Ollama descarga qwen2.5:1.5b-instruct solo)
make index                  # subconjunto Open-I → índice RAG + conocimiento + demo_images/ + calibración de umbrales
make seed                   # usuarios, pacientes, citas y un informe firmado de ejemplo (todo ficticio)
```

En Windows sin `make`, el script equivalente es `scripts\radioasist.ps1`:

```powershell
Copy-Item .env.example .env       # 'up' reemplaza las claves CAMBIAR_... por valores aleatorios
.\scripts\radioasist.ps1 up
.\scripts\radioasist.ps1 index
.\scripts\radioasist.ps1 seed
```

Abra **http://localhost:8088**. Otros objetivos: `make logs`, `make ps`, `make down`, `make check-llm`,
`make config-check`, `make calibrate`, `make eval`, `make test` (mismos nombres en el script de PowerShell).

> En equipos con poca RAM, `index`, `calibrate` y `eval` detienen temporalmente el `ai-service` (cargan los mismos
> modelos en un contenedor aparte) y lo vuelven a iniciar al terminar.

---

## Puesta en marcha — PC del laboratorio (RTX 5070)

1. **Driver NVIDIA** reciente compatible con **CUDA 12.8** (serie R570 o superior).
2. **Soporte de GPU en Docker:**
   - Linux: instale el **NVIDIA Container Toolkit** y reinicie Docker (`sudo nvidia-ctk runtime configure --runtime=docker`).
   - Windows: Docker Desktop con backend **WSL2** (el soporte GPU viene incluido con el driver de Windows).
3. Prueba rápida:

   ```bash
   docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu22.04 nvidia-smi
   ```

4. Levante el sistema:

   ```bash
   cp .env.lab.example .env    # DEVICE=cuda, TORCH_VARIANT=cu128, LLM_MODEL=qwen2.5:7b-instruct
   make secrets                # JWT_SECRET y POSTGRES_PASSWORD aleatorios
   make gpu-check              # nvidia-smi + torch.cuda dentro del ai-service + nvidia-smi dentro de ollama
   make up-gpu                 # docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
   make index GPU=1
   make seed
   ```

   PowerShell: `.\scripts\radioasist.ps1 gpu-check`, `up-gpu`, `index -Gpu`, `seed`.

**Por qué `cu128`:** la RTX 5070 (Blackwell, sm_120) solo está soportada desde **PyTorch 2.7 con CUDA 12.8**. El
`Dockerfile` del ai-service recibe `ARG TORCH_VARIANT=cpu|cu128`; el override `docker-compose.gpu.yml` construye la
imagen `radioasist/ai-service:gpu` con `cu128`, reserva la GPU para `ollama`, `ai-service` e `indexer` y fija
`DEVICE=cuda`. Si se pide `cuda` y no hay GPU, el ai-service **cae a CPU con un aviso en el log**; `/health` y el panel
del Administrador muestran el dispositivo y el nombre de la GPU.

### Nota sobre el Ollama nativo del laboratorio

Esa PC ya tiene Ollama instalado de forma nativa. **El sistema no lo usa** y no choca con él:

- el contenedor `ollama` **no publica ningún puerto** en el anfitrión (el ai-service lo alcanza por la red interna en
  `http://ollama:11434`); si necesita depurarlo, `make debug` lo publica en `127.0.0.1:11435`, **nunca en 11434**;
- si el Ollama nativo tiene modelos cargados en VRAM, **deténgalo mientras corre el sistema** para liberar la GPU:
  `systemctl stop ollama` en Linux, o cierre Ollama desde la bandeja del sistema en Windows.

### Despliegue en la PC del laboratorio (Ubuntu + GPU)

Para una PC con Ubuntu, RTX 5070, Docker y NVIDIA Container Toolkit ya instalados (si falta `make`:
`sudo apt install make`):

```bash
git clone https://github.com/AlexSLG/Modelo-Transformer-Medico.git radioasist
cd radioasist
cp .env.lab.example .env
nano .env                   # JWT_SECRET (openssl rand -hex 32), POSTGRES_PASSWORD, DEMO_*_PASSWORD y CORS_ORIGINS
make gpu-check              # la RTX 5070 debe aparecer en el host, en el ai-service (torch.cuda) y en ollama
make up-gpu                 # la primera vez descarga imágenes, pesos de BiomedCLIP y qwen2.5:7b-instruct (~15 GB)
make index GPU=1            # subconjunto de Hugging Face → índice RAG + demo_images/ + calibración
make seed                   # usuarios, pacientes y citas ficticios
```

Abra **http://IP:8088** desde cualquier equipo de la red (`hostname -I` muestra la IP de la PC). Ponga esa misma
dirección en `CORS_ORIGINS`, por ejemplo `http://192.168.1.50:8088`. Si el firewall está activo: `sudo ufw allow 8088/tcp`.
Solo el puerto 8088 (frontend) queda abierto a la red; la base de datos (5440), el backend (8010) y el ai-service
(8011) escuchan únicamente en `127.0.0.1`.

**Convivencia con el otro proyecto de esa PC.** Allí corren además los contenedores `ollama_server` (puerto 11434) y
`llm_backend` (puerto 8000). **No hay conflicto de puertos**: RadioAsist usa 8088, 8010, 8011 y 5440, y su contenedor
de Ollama no publica ningún puerto. Lo que sí se comparte son los **12 GB de VRAM** de la RTX 5070: RadioAsist
necesita unos 6–7 GB (qwen2.5:7b con contexto de 8192 ≈ 5–6 GB y BiomedCLIP + Grad-CAM ≈ 1 GB). Si `ollama_server`
tiene un modelo grande cargado, el LLM puede no caber y Ollama lo ejecutará parcial o totalmente en CPU (el informe
saldría más lento o por plantillas). Antes de la demo, revise `nvidia-smi` y, si hace falta, descargue el modelo del
otro proyecto (`docker exec ollama_server ollama stop <modelo>`), detenga ese contenedor mientras dura la demo, o use
un LLM más pequeño en `.env` (`LLM_MODEL=qwen2.5:3b-instruct`).

---

## Usuarios demo

Las contraseñas se leen de `.env` (`DEMO_*_PASSWORD`). Valores de `.env.example`:

| Rol | Correo | Contraseña |
|---|---|---|
| Médico | `medico@demo.pe` | `Medico#2026` |
| Asistente | `asistente@demo.pe` | `Asistente#2026` |
| Paciente | `paciente@demo.pe` | `Paciente#2026` |
| Administrador | `admin@demo.pe` | `Admin#2026` |

El seed crea además 8 pacientes ficticios (DNI `9000000x`), citas de hoy y de otros días, **2 estudios pendientes**
(con `demo_01` y `demo_03`) y un **informe firmado de ejemplo** para la paciente demo (Rosa), con una atención e
indicaciones. Cambie las contraseñas en `.env` antes de mostrar el sistema fuera del aula.

---

## Guion de demostración

Tiempo aproximado: 10–12 minutos. Tenga a mano la carpeta `demo_images/` (ver `demo_images/README.md` para saber qué
etiquetas trae cada imagen según el informe original).

1. **Login** (`http://localhost:8088`): mostrar el aviso de uso académico.
2. **Asistente** (`asistente@demo.pe`):
   1. *Pacientes → Registrar paciente*: registrar un paciente ficticio.
   2. *Agenda de citas*: crear una cita para hoy con la médica demo; cambiar su estado a "en espera".
   3. *Cargar radiografía*: subir `demo_images/demo_05.jpg` a ese paciente y asignarla a la médica.
3. **Médico** (`medico@demo.pe`):
   1. *Inicio*: la cita nueva aparece en "Citas de hoy" y el estudio en "Pendientes de informar".
   2. Abrir el estudio y pulsar **Analizar con IA**: se ve el avance por etapas (imagen → casos → mapas → informe).
   3. En la pantalla de análisis:
      - **pasar el cursor sobre cada oración**: se superpone el mapa de calor y la caja de su hallazgo;
      - ajustar la opacidad del mapa, hacer zoom con Ctrl + rueda (o doble clic) y arrastrar;
      - revisar las probabilidades (zero-shot, votos RAG y peso de cada uno), los **casos similares** (al pasar sobre
        una oración se resaltan los casos que la sustentan), el conocimiento citado, los tiempos y el modo del informe
        (`llm` o `plantilla`).
   4. **Aceptar**, **editar** (p. ej. matizar una oración) y **rechazar** oraciones; mostrar que *Firmar* se habilita
      solo cuando todas están revisadas. Marcar "Proponer este caso validado para el índice RAG" y pulsar **Firmar informe**.
   5. *Pacientes → ficha*: el informe firmado aparece en la historia; registrar una **atención** con indicaciones.
4. **Paciente** (`paciente@demo.pe`):
   1. *Mi historia*: solo informes **firmados**, con la imagen y los mapas de las oraciones aceptadas, e indicaciones.
   2. Pulsar **Explicarme este informe** (lenguaje sencillo, generado a partir del informe firmado, nunca del borrador).
   3. *Mis citas*: próximas y pasadas.
5. **Administrador** (`admin@demo.pe`):
   1. *Usuarios y roles*: crear, desactivar y restablecer la contraseña de un usuario.
   2. *Mantenimiento IA*: estado de ai-service, Ollama (modelo cargado), dispositivo e índice; **bajar el umbral "presente"**
      de un hallazgo, guardar y volver a analizar un estudio para mostrar que el cambio se aplica (la configuración
      queda versionada).
   3. *Nuevos aprendizajes*: aprobar el caso propuesto por la médica (entra al índice RAG), subir un `.md` de conocimiento y
      ver las estadísticas de feedback (aceptadas / editadas / rechazadas por hallazgo).
   4. *Auditoría*: quién vio, editó o firmó qué y cuándo.
6. **Respaldo sin LLM** (opcional): `docker stop radioasist-ollama-1` y volver a analizar: el informe se genera con
   plantillas y la interfaz indica el modo `plantilla`. Luego `docker start radioasist-ollama-1`.
   Use `docker stop` y no `docker compose stop ollama`: Compose también detendría los servicios que dependen de
   Ollama (ai-service y backend).

---

## Evaluación

```bash
make eval          # PowerShell: .\scripts\radioasist.ps1 eval      (GPU: make eval GPU=1)
make eval-quick    # versión corta para comprobar que todo funciona
```

Usa **solo el conjunto de prueba** separado por el indexador (400 estudios de Open-I nunca indexados) con semillas fijas y genera:

- `reports/metrics.md` y `reports/metrics.json`;
- `reports/roc_curves.png` (ROC por hallazgo, zero-shot frente a zero-shot + RAG) y `reports/confusion.png`.

Mide: AUC, F1, precisión y sensibilidad por hallazgo y macro (**baseline zero-shot frente a RAG**); BLEU-4,
ROUGE-L y BERTScore (`distilbert-base-uncased`) del informe en inglés frente al informe real
(**plantilla**, **LLM sin RAG** y **LLM con RAG**, sobre `EVAL_REPORT_SAMPLES` estudios); tiempos por etapa y
memoria. La IoU de los mapas queda como **N/A** porque el subconjunto no trae cajas delimitadoras.

Antes de evaluar, `make index` ejecuta `scripts/calibrate.py`, que elige el peso de fusión y los umbrales por
hallazgo **con validación cruzada leave-one-out sobre el índice** (nunca sobre la prueba). No se entrena ningún modelo.
Resultado en `reports/calibration.md`.

Resultados en la PC del equipo (CPU): ver [`reports/metrics.md`](reports/metrics.md).

---

## Pruebas

```bash
make test          # PowerShell: .\scripts\radioasist.ps1 test
```

- **backend** (`backend/tests`, SQLite temporal, sin red): login, token inválido, RBAC por rol en cada tipo de
  endpoint, un paciente no puede leer el informe de otro, un médico no puede modificar el informe de otro, la firma
  exige revisar todas las oraciones, el informe firmado no se puede modificar, la auditoría registra la firma.
- **ai-service** (`ai-service/tests`): pruebas unitarias (configuración, fusión, votos kNN, máscara torácica,
  cajas, fragmentado del conocimiento, validación y respaldo del LLM) y una prueba **de punta a punta** contra el
  servicio en ejecución con una imagen de `demo_images/` que comprueba hallazgos, mapas, informe trazable, casos
  similares sin fuga del conjunto de prueba y tiempos (se omite si el ai-service no está disponible).

---

## Cómo funciona el pipeline de IA

1. **Visión (Transformer):** BiomedCLIP (`microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`, ViT-B/16 +
   PubMedBERT) codifica la radiografía (rellenada a cuadrado, 224 px).
2. **Hallazgos zero-shot:** para cada uno de los 8 hallazgos de `ai-service/config/findings.yaml` se compara la imagen
   con *prompts* positivos y negativos (ensamble de frases). El margen se estandariza con estadísticas del índice y se
   convierte en probabilidad con la prevalencia como sesgo.
3. **RAG de casos:** búsqueda kNN en `rag_cases` (pgvector, HNSW, coseno). Los 15 vecinos votan cada hallazgo
   (ponderado por similitud); se muestran los 5 más parecidos con su informe real. La probabilidad final es
   `0,4 · zero-shot + 0,6 · votos RAG` (pesos elegidos por calibración y editables por el Administrador).
4. **Mapas de calor:** Grad-CAM sobre el último bloque del ViT con objetivo "similitud con el prompt positivo menos
   el negativo", restringido a una máscara torácica clásica (CLAHE + Otsu + envolvente convexa, sin entrenamiento),
   suavizado y con caja de la región de mayor masa.
5. **RAG de conocimiento:** fragmentos de `ai-service/knowledge/*.md` (glosario Fleischner, Radiopaedia, MedlinePlus,
   BTS) embebidos con `multilingual-e5-small` en `rag_knowledge`.
6. **Informe:** el LLM de Ollama recibe solo los hallazgos detectados, una oración guía por hallazgo, el conocimiento y
   los casos similares, y debe responder un **JSON con esquema** (el `finding_id` está restringido a los hallazgos
   detectados). Se valida: se descartan hallazgos inventados, texto copiado del contexto e impresiones que contradicen
   los hallazgos; lo descartado se completa con **plantillas**. Si Ollama no responde en `LLM_TIMEOUT_S` (60 s) el
   informe entero sale por plantillas. La sección *Técnica* es siempre fija. Cada oración guarda su hallazgo, su
   confianza, los casos y fragmentos que la sustentan.

---

## Estructura del repositorio

```
.
├── docker-compose.yml          # base, 100 % CPU
├── docker-compose.gpu.yml      # override GPU (RTX 5070, cu128)
├── docker-compose.debug.yml    # publica Ollama en 127.0.0.1:11435
├── .env.example / .env.lab.example
├── Makefile · scripts/radioasist.ps1
├── ai-service/                 # FastAPI + BiomedCLIP + RAG + Grad-CAM + informe
│   ├── app/                    # vision, findings, heatmaps, rag/, report/, analyzer, main
│   ├── config/findings.yaml    # hallazgos, prompts, umbrales base, plantillas
│   ├── knowledge/              # documentos de conocimiento con fuentes
│   ├── indexer/run.py          # subconjunto HF → pgvector + demo_images
│   ├── scripts/                # calibrate.py, evaluate.py
│   └── tests/
├── backend/                    # FastAPI + SQLAlchemy + Alembic + seed
│   ├── app/routers/            # auth_users, clinical, studies, portal_admin
│   ├── alembic/
│   └── tests/
├── frontend/                   # React + Vite + TypeScript + Tailwind (español)
├── data/DATASET_CARD.md        # origen, licencia, partición y conteos del subconjunto
├── demo_images/                # 10 radiografías de prueba (no indexadas)
├── reports/                    # calibration.md, metrics.md/json, gráficos
└── ROADMAP.md                  # funcionalidades futuras [F] por rol
```

---

## Limitaciones y problemas conocidos

- **Rendimiento diagnóstico modesto.** BiomedCLIP se usa sin ajuste fino (zero-shot + kNN). Los hallazgos
  frecuentes (normal, cardiomegalia, derrame) se separan razonablemente; los **raros** (neumotórax, edema, nódulo)
  tienen muy pocos ejemplos en el subconjunto y su detección es poco fiable. Ver `reports/metrics.md`.
- **Etiquetas débiles:** salen de los campos MeSH/Problems de Open-I, no de una lectura dedicada; hay ruido.
- **Los mapas de calor son explicaciones aproximadas** (Grad-CAM de un modelo zero-shot), no segmentaciones. No hay
  cajas de referencia para medir IoU.
- **LLM pequeño en CPU:** qwen2.5:1.5b a veces devuelve texto que la validación descarta (copiado del contexto o
  contradictorio); esas oraciones se completan con plantillas y la interfaz lo indica. En la PC del laboratorio
  (qwen2.5:7b en GPU) la redacción es más fluida.
- **Informes de referencia en inglés:** los casos similares muestran el informe original de Open-I en inglés; las
  métricas de texto se calculan en inglés.
- **Sin separación a nivel de paciente:** Open-I no publica el identificador de paciente.
- Solo proyección **frontal**, PNG/JPG (DICOM queda para el futuro), sin comparación con estudios previos.
- La memoria del PC del equipo (≈ 7,4 GB para Docker) no permite cargar dos copias de los modelos a la vez: por eso
  `index`, `calibrate` y `eval` pausan el ai-service.

---

## Aviso ético y de datos

- **Uso académico.** El sistema no reemplaza el juicio clínico ni la lectura de un radiólogo. El paciente **nunca** ve
  resultados de IA sin la firma del médico y solo accede a sus propios datos (controlado en el backend, no solo en la
  interfaz).
- **Datos:** subconjunto de la *Indiana University Chest X-ray Collection* (OpenI, NLM) obtenido de Hugging Face
  (`ykumards/open-i`), desidentificado por la fuente, licencia **CC BY-ND 4.0**; ver `data/DATASET_CARD.md`.
  Las radiografías subidas al sistema se re-codifican para **eliminar sus metadatos**.
- **Modelos:** BiomedCLIP (MIT, Microsoft), multilingual-e5-small (MIT), Qwen2.5 (licencia de Qwen) vía Ollama.
- **Sesgos:** un único hospital de EE. UU., población y equipos no representativos del contexto local.
- **Responsabilidad:** las correcciones del médico se registran como feedback y en la bitácora de auditoría; los
  casos solo entran al índice tras la aprobación del Administrador.
