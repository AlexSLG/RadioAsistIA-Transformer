# Enlace al sistema: https://king-trace-location-pizza.trycloudflare.com/login
# RadioAsist IA

Prototipo académico de **apoyo al informe preliminar de radiografías de tórax** para un consultorio pequeño.
Combina un **Transformer de visión-lenguaje médico (BiomedCLIP)** con un **linear probe** entrenado sobre sus
embeddings, **RAG** (casos similares + conocimiento radiológico en pgvector) y un **LLM local (Ollama)** que redacta
un borrador en español en el que **cada oración está vinculada a su hallazgo, a su mapa de calor y a sus fuentes**.
El médico acepta, edita o rechaza cada oración y firma; recién entonces el paciente puede ver el informe y descargarlo
en PDF.

> **Aviso:** prototipo de uso exclusivamente académico. **No es un dispositivo médico**, no está validado
> clínicamente y no debe usarse para diagnosticar. Todo resultado es un borrador preliminar que requiere la revisión y
> la firma de un médico. Los pacientes, citas y usuarios del sistema son **ficticios**.

---

## Contenido

1. [Resultados](#resultados)
2. [Arquitectura](#arquitectura)
3. [Datos y partición](#datos-y-partición)
4. [Modelo: zero-shot, linear probe y ensamble](#modelo-zero-shot-linear-probe-y-ensamble)
5. [Requisitos](#requisitos)
6. [Puesta en marcha — CPU](#puesta-en-marcha--cpu)
7. [Puesta en marcha — GPU (RTX 5070)](#puesta-en-marcha--gpu-rtx-5070)
8. [Acceso público temporal (Cloudflare Tunnel)](#acceso-público-temporal-cloudflare-tunnel)
9. [Reproducir el entrenamiento y la evaluación](#reproducir-el-entrenamiento-y-la-evaluación)
10. [Usuarios demo](#usuarios-demo)
11. [Funcionalidades por rol y capturas](#funcionalidades-por-rol-y-capturas)
12. [Guion de demostración](#guion-de-demostración)
13. [Pruebas](#pruebas)
14. [Cómo funciona el pipeline de IA](#cómo-funciona-el-pipeline-de-ia)
15. [Estructura del repositorio](#estructura-del-repositorio)
16. [Limitaciones y problemas conocidos](#limitaciones-y-problemas-conocidos)
17. [Ética, privacidad y licencias](#ética-privacidad-y-licencias)

---

## Resultados

Conjunto de **prueba fijo de 400 estudios** (los mismos de la línea base del Sprint 2), nunca usados para entrenar,
calibrar ni indexar. AUC macro sobre los 8 hallazgos con **IC 95 % por bootstrap (1000 réplicas, semilla 42)**;
umbrales por hallazgo elegidos en validación.

<!-- RESULTADOS:INICIO -->
| Modelo | AUC macro | IC 95 % | F1 macro | IC 95 % | Precisión | Sensibilidad |
|---|---|---|---|---|---|---|
| Base · zero-shot BiomedCLIP | 0.723 | [0.672, 0.777] | 0.244 | [0.184, 0.304] | 0.235 | 0.327 |
| Base + RAG (votos kNN) | 0.752 | [0.704, 0.808] | 0.346 | [0.262, 0.415] | 0.317 | 0.419 |
| Ajustado A · linear probe (lineal) | 0.808 | [0.748, 0.857] | 0.376 | [0.273, 0.463] | 0.379 | 0.426 |
| Ajustado B · linear probe (MLP) | 0.840 | [0.800, 0.878] | 0.440 | [0.328, 0.529] | 0.439 | 0.489 |
| Alternativo · ensamble ZS + RAG + probe **(desplegado)** | 0.841 | [0.801, 0.878] | 0.438 | [0.336, 0.525] | 0.390 | 0.530 |

Pesos del ensamble elegidos en validación: zero-shot 0,0 · RAG 0,2 · probe 0,8. Calidad del texto del informe (30 estudios, en inglés frente al informe real):

| Variante | BLEU-4 | ROUGE-L | BERTScore F1 | Informes LLM / plantilla |
|---|---|---|---|---|
| Plantilla (sin LLM, sin RAG) | 0.024 | 0.178 | 0.810 | 0 / 30 |
| LLM sin RAG | 0.019 | 0.157 | 0.782 | 30 / 0 |
| LLM con RAG (casos + conocimiento, few-shot) | 0.037 | 0.217 | 0.824 | 30 / 0 |

Latencia en CPU (mediana): ~14 s por análisis completo (visión 0,3 s, mapas 1,1 s, LLM ~13 s).
<!-- RESULTADOS:FIN -->

Detalle completo (AUC/F1/precisión/sensibilidad por hallazgo, sesgo por sexo, latencias, memoria, E2 del texto):
[`reports/metrics.md`](reports/metrics.md). Figuras: [`reports/roc_curves.png`](reports/roc_curves.png),
[`reports/model_comparison.png`](reports/model_comparison.png), [`reports/confusion.png`](reports/confusion.png),
[`reports/learning_curves.png`](reports/learning_curves.png), [`reports/overfitting.png`](reports/overfitting.png),
[`reports/data_size_curve.png`](reports/data_size_curve.png), errores por clase en [`reports/errors/`](reports/errors/)
y validación de mapas en [`reports/heatmap_iou.md`](reports/heatmap_iou.md).

---

## Arquitectura

```mermaid
flowchart LR
    U["Navegador<br/>Médico · Asistente · Paciente · Admin"] -->|HTTP :8088| FE["frontend<br/>React + Vite + Tailwind<br/>(nginx)"]
    CF["cloudflared<br/>(perfil public)"] -.->|túnel HTTPS| FE
    FE -->|/api| BE["backend<br/>FastAPI · JWT · RBAC · auditoría<br/>PDF · notificaciones · triaje"]
    BE -->|SQLAlchemy| DB[("PostgreSQL 16 + pgvector<br/>historia clínica · rag_cases · rag_knowledge")]
    BE -->|HTTP interno| AI["ai-service<br/>BiomedCLIP · linear probe · kNN-RAG<br/>Grad-CAM · e5-small · chat RAG"]
    AI -->|pgvector| DB
    AI -->|HTTP interno<br/>no publicado| OL["ollama<br/>qwen2.5 (1.5B CPU / 7B GPU)"]
    IDX["indexer (perfil tools)<br/>Open-I → partición + índice"] -->|embeddings| DB
    BE --- VOL[("/data/images<br/>StorageService")]
    AI --- VOL
```

| Servicio | Puerto en el anfitrión | Función |
|---|---|---|
| `frontend` | `8088` | SPA en español servida por nginx; solo habla con el backend (`/api`). |
| `backend` | `8010` (127.0.0.1) | API REST, autenticación con límite de intentos, RBAC en cada endpoint, auditoría, PDF, notificaciones. |
| `ai-service` | `8011` (127.0.0.1) | Hallazgos (zero-shot + RAG + probe), mapas de calor, casos similares, informe, triaje, chat RAG. |
| `db` | `5440` (127.0.0.1) | PostgreSQL 16 con pgvector (índices HNSW). |
| `ollama` | **no publicado** | LLM local. `docker-compose.debug.yml` lo publica en `127.0.0.1:11435`. |
| `indexer` | — | Perfil `tools`: partición formal, índice RAG, embeddings en caché, `demo_images/`. |
| `screenshots` | — | Perfil `tools`: Playwright headless para `make screenshots`. |
| `cloudflared` | — | Perfil `public`: túnel temporal hacia el frontend. |

---

## Datos y partición

Fuente: *Indiana University Chest X-ray Collection* (OpenI, NLM) en Hugging Face (`ykumards/open-i`), leída en
streaming. Se usan **todos los estudios frontales válidos** (3580) con 8 hallazgos multietiqueta derivados de
MeSH/Problems (etiquetas débiles). Partición con semilla 42, guardada en [`data/splits.json`](data/splits.json):

| Partición | Estudios | Uso |
|---|---|---|
| Entrenamiento | 2703 | entrena el linear probe y **es el índice RAG** |
| Validación | 477 (~15 %, estratificada por el hallazgo más raro de cada estudio) | early stopping, umbrales por hallazgo, pesos del ensamble |
| Prueba | 400 | solo evaluación final; idénticos a la línea base |

**Sin fuga:** cada estudio está en una sola partición (verificado: intersecciones vacías) y ni validación ni prueba
están en el índice RAG. Conteos por hallazgo y licencia: [`data/DATASET_CARD.md`](data/DATASET_CARD.md).

---

## Modelo: zero-shot, linear probe y ensamble

1. **Zero-shot (línea base):** margen de similitud entre la imagen y prompts positivos/negativos de BiomedCLIP,
   estandarizado con estadísticas del índice.
2. **Votos RAG:** los 15 vecinos más parecidos del índice votan cada hallazgo, ponderados por similitud.
3. **Linear probe:** BiomedCLIP queda **congelado**; sobre sus embeddings de 512 dimensiones (en caché) se entrenan dos
   cabezas multietiqueta con PyTorch:

   | | A · lineal | B · MLP |
   |---|---|---|
   | Arquitectura | 512 → 8 | 512 → 256 → ReLU → Dropout 0,3 → 8 |
   | Optimizador | AdamW, lr 1e-3, weight decay 0,5 | AdamW, lr 3e-4, weight decay 0,1 |
   | Pérdida | BCE con `pos_weight` = neg/pos (tope 20) | igual |
   | Parada temprana | paciencia 25 sobre la pérdida de validación (máx. 300 épocas) | igual |

   Hiperparámetros en [`ai-service/config/probe.yaml`](ai-service/config/probe.yaml), elegidos con una rejilla
   **solo en validación**. Entrenamiento: **≈ 80 s en CPU** para ambas cabezas. Se guarda la mejor por AUC de
   validación en `ai-service/models/probe_v1.pt` y se registra en `model_config`. Curvas en TensorBoard
   (`reports/tensorboard/`, `tensorboard --logdir reports/tensorboard`) y en PNG. La figura de **sobreajuste
   controlado** muestra la misma MLP sin regularización: la pérdida de validación se dispara mientras la de
   entrenamiento llega a ~0.
4. **Ensamble:** `p = w_zs · zero-shot + w_rag · votos RAG + w_probe · probe`, con pesos elegidos por búsqueda en
   rejilla (paso 0,1) que maximiza la AUC macro de validación. Umbrales "presente"/"dudoso" por hallazgo calibrados en
   validación (F1 máximo; "dudoso" con sensibilidad ≥ 0,7). Si una fuente falta, sus pesos se renormalizan.

El Administrador elige el **modo de inferencia** (zero-shot / zero-shot + RAG / linear probe / ensamble) en
*Mantenimiento IA*; cada modo trae sus pesos y umbrales de validación. Por defecto se usa el **ensamble**, que obtuvo la
mejor AUC de validación. La pantalla de análisis del médico muestra la contribución de cada fuente por hallazgo.

---

## Requisitos

| | CPU (PC del equipo) | GPU (PC del laboratorio) |
|---|---|---|
| Docker | Docker Desktop (WSL2) o Docker Engine + Compose v2 | Igual + soporte GPU |
| RAM para Docker | **8 GB mínimo** (probado con 7,4 GB), 16 GB recomendado | 16 GB o más |
| GPU | — | NVIDIA RTX 5070 (Blackwell, sm_120), 12 GB VRAM |
| Disco | ~20 GB libres | ~30 GB |
| Internet | Solo la primera vez (imágenes Docker, pesos, dataset) | Igual |

Tiempos en CPU: análisis completo **≈ 15–45 s** por radiografía (visión ~0,3 s, mapas ~1,5 s, LLM 1.5B 10–40 s);
`make index` ≈ 15–20 min la primera vez; `make train-probe` ≈ 2 min.

Si el disco del sistema está lleno, en `.env` puede apuntar los datos a otra unidad:

```env
IMAGES_DATA=./.docker-data/images
AI_DATA=./.docker-data/ai_data
HF_CACHE=./.docker-data/hf_cache
OLLAMA_MODELS=./.docker-data/ollama
```

---

## Puesta en marcha — CPU

```bash
make env            # .env desde .env.example con JWT_SECRET y clave de BD aleatorios
make up             # construye y levanta todo (Ollama descarga qwen2.5:1.5b-instruct)
make index          # partición + índice RAG + embeddings + linear probe + pesos del ensamble
make seed           # usuarios, pacientes, citas, un informe firmado y estudios pendientes (ficticios)
```

En Windows sin `make`, el equivalente es `scripts\radioasist.ps1`:

```powershell
Copy-Item .env.example .env
.\scripts\radioasist.ps1 up
.\scripts\radioasist.ps1 index
.\scripts\radioasist.ps1 seed
```

Abra **http://localhost:8088**. Otros objetivos (mismos nombres en PowerShell): `logs`, `ps`, `down`, `check-llm`,
`config-check`, `train-probe`, `eval`, `eval-quick`, `test`, `screenshots`, `public`, `public-url`, `public-down`.

> Con poca RAM, `index`, `train-probe` y `eval` detienen el `ai-service` mientras corren (cargan los mismos modelos en
> un contenedor aparte) y lo vuelven a iniciar al terminar.

**LLM más grande en CPU (opcional):** `LLM_MODEL=qwen2.5:3b-instruct` en `.env` redacta mejor y con menos
contradicciones, pero tarda ~2× más (≈ 25–80 s por informe); suba `LLM_TIMEOUT_S=120`.

---

## Puesta en marcha — GPU (RTX 5070)

1. Driver NVIDIA compatible con **CUDA 12.8** (R570 o superior) y soporte GPU en Docker (NVIDIA Container Toolkit en
   Linux; WSL2 en Windows). Prueba: `docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu22.04 nvidia-smi`.
2. Levante el sistema:

   ```bash
   cp .env.lab.example .env    # DEVICE=cuda, TORCH_VARIANT=cu128, LLM_MODEL=qwen2.5:7b-instruct
   make secrets                # JWT_SECRET y POSTGRES_PASSWORD aleatorios
   make gpu-check              # nvidia-smi en el host, torch.cuda en el ai-service y nvidia-smi en ollama
   make up-gpu
   make index GPU=1
   make seed
   ```

**Por qué `cu128`:** la RTX 5070 (sm_120) requiere **PyTorch 2.7 con CUDA 12.8**. El `Dockerfile` del ai-service recibe
`ARG TORCH_VARIANT=cpu|cu128`; `docker-compose.gpu.yml` construye `radioasist/ai-service:gpu`, reserva la GPU y fija
`DEVICE=cuda`. Si no hay GPU, el ai-service **cae a CPU con un aviso**. El código de GPU se mantiene aunque el
desarrollo del Sprint 3 se hizo en CPU.

**Convivencia con otro Ollama.** El contenedor `ollama` de RadioAsist **no publica puertos** (usa la red interna), por
lo que no choca con un Ollama nativo ni con otros contenedores en 11434/8000. Sí se comparten los 12 GB de VRAM:
RadioAsist necesita ~6–7 GB; si otro proceso tiene un modelo grande cargado, descárguelo antes de la demo
(`docker exec ollama_server ollama stop <modelo>` o `systemctl stop ollama`).

**Despliegue en Ubuntu desde el repositorio:**

```bash
git clone https://github.com/AlexSLG/RadioAsistIA-Transformer.git radioasist && cd radioasist
cp .env.lab.example .env && nano .env   # JWT_SECRET, POSTGRES_PASSWORD, DEMO_*_PASSWORD
make gpu-check && make up-gpu && make index GPU=1 && make seed
```

Abra **http://IP:8088** desde la red local (`hostname -I`). Solo el 8088 queda expuesto; backend, ai-service y base de
datos escuchan en `127.0.0.1`. Firewall: `sudo ufw allow 8088/tcp`.

---

## Acceso público temporal (Cloudflare Tunnel)

Para mostrar el prototipo fuera de la red local sin abrir puertos ni crear cuenta:

```bash
make public         # levanta cloudflared (perfil public) y muestra la URL https://<aleatorio>.trycloudflare.com
make public-url     # vuelve a mostrar la URL
make public-down    # cierra el túnel
```

PowerShell: `.\scripts\radioasist.ps1 public` / `public-url` / `public-down`.

> **Advertencias:** la URL es pública mientras el túnel esté activo y cambia en cada reinicio.
> **Antes de abrirlo, cambie todas las contraseñas `DEMO_*_PASSWORD`** (y vuelva a ejecutar `make seed-reset` o
> restablézcalas desde el panel) y use **solo datos ficticios**. El login limita a 5 intentos fallidos cada 5 minutos
> por IP y por correo (HTTP 429). El túnel rápido de Cloudflare no tiene SLA: úselo solo para demostraciones breves y
> ciérrelo al terminar.

---

## Reproducir el entrenamiento y la evaluación

Todo usa semillas fijas (42) y los mismos 400 estudios de prueba.

```bash
make index          # (1) partición, índice RAG y embeddings en caché → data/splits.json, DATASET_CARD
make train-probe    # (2) linear probe A y B + pesos/umbrales del ensamble en validación (~2 min en CPU)
make eval           # (3) comparativa en prueba → reports/metrics.md|json y figuras (~30–60 min en CPU por E2)
make eval-quick     #     versión corta para comprobar que todo funciona
docker compose run --rm --no-deps ai-service python scripts/heatmap_iou.py   # (4) IoU con cajas NIH (~4 min, tope 45)
make screenshots    # (5) capturas 1920×1080 → reports/screenshots/
```

`make eval` compara **zero-shot base, zero-shot + RAG, probe A, probe B y ensamble** (AUC/F1/P/R por hallazgo y
macro con IC bootstrap), genera la matriz de confusión del modelo desplegado, las ROC comparativas, hasta 3 falsos
positivos y 3 falsos negativos por hallazgo con su mapa (`reports/errors/`), el análisis por sexo (inferido del texto
de indicación; la edad viene anonimizada), la calidad del texto (BLEU-4, ROUGE-L, BERTScore) **plantilla vs LLM sin
RAG vs LLM con RAG** en 30 estudios, y las latencias por etapa y la memoria. La línea base del Sprint 2 queda en
`reports/baseline_sprint2.md`.

---

## Usuarios demo

Las contraseñas se leen de `.env` (`DEMO_*_PASSWORD`). Valores de `.env.example`:

| Rol | Correo | Contraseña |
|---|---|---|
| Médico | `medico@demo.pe` | `Medico#2026` |
| Asistente | `asistente@demo.pe` | `Asistente#2026` |
| Paciente | `paciente@demo.pe` | `Paciente#2026` |
| Administrador | `admin@demo.pe` | `Admin#2026` |

El seed crea 8 pacientes ficticios, citas de la semana, un **informe firmado** de la paciente demo (Rosa), un **estudio
de control pendiente** de Rosa (para la comparación con el previo) y otros estudios pendientes con su triaje de urgencia.

---

## Funcionalidades por rol y capturas

Capturas generadas con `make screenshots` en [`reports/screenshots/`](reports/screenshots/).

| Rol | Funcionalidades |
|---|---|
| **Médico** | Bandeja con **URGENTES primero** (badge rojo: neumotórax, edema o derrame "presente"); análisis con mapa de calor por oración, casos similares, conocimiento citado y **contribución de cada fuente**; aceptar/editar/rechazar y firmar; **comparación con el estudio previo** (nuevo / persiste / resuelto); **asistente de consulta RAG** con fuentes citadas; **PDF** del informe firmado; agenda semanal. |
| **Asistente** | Pacientes, carga de radiografías (con triaje automático), **calendario semanal y diario** con colores por estado y vista de lista; notificación cuando el médico marca una cita como atendida. |
| **Paciente** | Solo informes firmados, con los mapas de las oraciones aceptadas, explicación en lenguaje sencillo, **descarga en PDF**, citas; notificación de informe nuevo. |
| **Administrador** | Usuarios y roles; **modo de inferencia** y métricas de prueba; umbrales, pesos y **hallazgos urgentes**; casos propuestos al índice; conocimiento; auditoría. |

| | |
|---|---|
| ![Login](reports/screenshots/01_login.png) | ![Bandeja del médico con urgente](reports/screenshots/02_medico_dashboard_urgente.png) |
| ![Análisis con oración y mapa](reports/screenshots/03_analisis_oracion_mapa.png) | ![Comparación con el previo](reports/screenshots/04_comparacion_estudio_previo.png) |
| ![Asistente de consulta](reports/screenshots/05_asistente_chat.png) | ![PDF del informe](reports/screenshots/06_pdf_primera_pagina.png) |
| ![Calendario del asistente](reports/screenshots/07_asistente_calendario_semana.png) | ![Historia del paciente](reports/screenshots/08_paciente_historia.png) |
| ![Panel IA del administrador](reports/screenshots/09_admin_panel_ia.png) | ![Gestión de usuarios](reports/screenshots/10_admin_usuarios.png) |

---

## Guion de demostración

Tiempo aproximado: 12–15 minutos.

1. **Login:** aviso de uso académico.
2. **Asistente:** registrar un paciente, ver el **calendario semanal**, crear una cita y subir `demo_images/demo_05.jpg`
   (el triaje marca URGENTE si detecta un hallazgo crítico "presente").
3. **Médico:**
   1. *Inicio*: el banner rojo y los estudios urgentes aparecen primero.
   2. Abrir el estudio de control de Rosa → **Analizar con IA** → pasar el cursor por cada oración (mapa y caja),
      revisar la **contribución zero-shot / RAG / probe** de cada hallazgo y la **comparación con el estudio previo**.
   3. Abrir el **Asistente** (botón inferior derecho) y preguntar por los signos del hallazgo principal: la respuesta
      cita [C#] conocimiento y [K#] casos.
   4. Aceptar, editar y rechazar oraciones; **firmar**; **descargar el PDF**.
4. **Paciente:** la campana muestra "Nuevo informe disponible"; ver el informe, "Explicarme este informe" y **PDF**.
5. **Administrador:** *Mantenimiento IA* → cambiar el **modo de inferencia**, ver las métricas de prueba, marcar qué
   hallazgos son urgentes; *Usuarios*; *Auditoría* (incluye descargas de PDF y consultas del asistente).
6. **Respaldo sin LLM** (opcional): `docker stop radioasist-ollama-1` → el informe sale por plantillas y el chat en
   modo extractivo. Luego `docker start radioasist-ollama-1`.

---

## Pruebas

```bash
make test          # PowerShell: .\scripts\radioasist.ps1 test
```

- **backend** (22 pruebas, SQLite temporal, sin red): login, token alterado, RBAC por rol, aislamiento entre pacientes
  y entre médicos, firma, auditoría, **PDF** (médico, paciente propio, ajeno y rol sin permiso), **triaje y orden por
  urgencia**, **comparación con el previo**, **notificaciones** (firma y cita atendida), modo de inferencia solo para
  el Administrador y **límite de intentos de login**.
- **ai-service**: unitarias (configuración, fusión de 3 fuentes con renormalización, votos kNN por lote, partición
  estratificada determinista, checkpoint del probe, umbrales y bootstrap reproducibles, redacción dudoso/presente,
  few-shot desde la base de conocimiento, corrección de redacción incoherente del LLM) y una prueba de punta a punta
  contra el servicio en ejecución.

---

## Cómo funciona el pipeline de IA

1. **Visión:** BiomedCLIP (`microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`) codifica la radiografía
   (rellenada a cuadrado, 224 px) en un embedding de 512 dimensiones.
2. **Hallazgos:** zero-shot + votos de los 15 casos más similares + linear probe, fusionados con los pesos del modo
   activo; estados *presente* / *dudoso* / *ausente* según los umbrales por hallazgo.
3. **Triaje:** al subir un estudio se ejecuta solo esta etapa; si un hallazgo urgente sale "presente" el estudio se
   marca URGENTE.
4. **Mapas de calor:** Grad-CAM sobre el último bloque del ViT (objetivo: similitud con el prompt positivo menos el
   negativo), restringido a una máscara torácica, con la caja de la región de mayor masa. Validado contra cajas de
   radiólogo de NIH ChestX-ray14 leídas por rangos HTTP desde los ZIP de Hugging Face, sin descargar el dataset
   (`scripts/heatmap_iou.py`, ~4 min en CPU): pointing game 39 % frente a 22 % del azar (`reports/heatmap_iou.md`).
5. **RAG de conocimiento:** fragmentos de `ai-service/knowledge/*.md` embebidos con `multilingual-e5-small`.
6. **Informe:** el LLM recibe los hallazgos detectados, oraciones guía, conocimiento, casos similares y **dos ejemplos
   few-shot** construidos con la redacción sugerida de la base de conocimiento; debe devolver JSON con esquema. Se
   descartan hallazgos inventados, texto copiado e impresiones contradictorias, y se reemplaza toda oración cuya
   redacción no coincide con su estado ("dudoso" debe ser prudente; "presente", afirmativo). Sin LLM, plantillas.
7. **Asistente de consulta:** recupera conocimiento y casos del análisis, responde en español citando [C#]/[K#] y
   elimina citas inexistentes; sin LLM devuelve los fragmentos recuperados.

---

## Estructura del repositorio

```
.
├── docker-compose.yml          # base CPU + perfiles tools (indexer, screenshots) y public (cloudflared)
├── docker-compose.gpu.yml      # override GPU (RTX 5070, cu128)
├── docker-compose.debug.yml    # publica Ollama en 127.0.0.1:11435
├── .env.example / .env.lab.example
├── Makefile · scripts/radioasist.ps1 · scripts/screenshots.py
├── ai-service/
│   ├── app/                    # vision, findings, probe, batch, metrics, heatmaps, rag/, report/ (chat), analyzer, main
│   ├── config/                 # findings.yaml (hallazgos, umbrales, urgentes), probe.yaml (hiperparámetros)
│   ├── indexer/                # run.py, splits.py (partición formal)
│   ├── knowledge/              # documentos de conocimiento con fuentes
│   ├── models/                 # probe_v1*.pt, fusion_v1.json
│   ├── scripts/                # train_probe, fit_fusion, evaluate, heatmap_iou, calibrate
│   └── tests/
├── backend/                    # FastAPI + SQLAlchemy + Alembic (0001, 0002) + PDF + seed
├── frontend/                   # React + Vite + TypeScript + Tailwind (español)
├── data/                       # DATASET_CARD.md, splits.json
├── demo_images/                # 10 radiografías de prueba (no indexadas)
├── reports/                    # metrics, figuras, errors/, screenshots/, tensorboard/, heatmap_iou
├── LICENSE                     # MIT (código) + nota de licencias de datos y modelos
└── ROADMAP.md
```

---

## Limitaciones y problemas conocidos

- **Etiquetas débiles y pocos casos raros:** las etiquetas salen de MeSH/Problems de Open-I. Neumotórax tiene 16 casos
  de entrenamiento y 3 de prueba, edema 68 y 9: sus métricas tienen intervalos de confianza muy amplios y su detección
  no es fiable. El triaje URGENTE es una ayuda de priorización, **no** un sistema de alerta clínica.
- **Un solo hospital (EE. UU.)** y separación por estudio, no por paciente (Open-I no publica el identificador).
- **Mapas de calor aproximados:** explican el modelo, no segmentan la lesión. Con 150 cajas de radiólogo de NIH
  ChestX-ray14, Grad-CAM pone su máximo dentro de la caja en el **39 %** de los casos (caja centrada al azar: 22 %;
  cardiomegalia 76 %, consolidación 68 %), pero su IoU media (0,12) no supera a esa línea base y en **neumotórax** casi
  nunca acierta (4 %). La similitud de parches rinde peor (10 %), por eso la interfaz usa Grad-CAM. Ver
  [`reports/heatmap_iou.md`](reports/heatmap_iou.md).
- **LLM pequeño en CPU:** qwen2.5:1.5b produce oraciones que la validación reemplaza por plantillas; la interfaz lo
  indica. Los informes de referencia y las métricas de texto están en inglés.
- **Sesgo por edad no medible:** la edad está anonimizada en Open-I; el sexo se infiere del texto y falta en muchos
  estudios.
- Solo proyección frontal en PNG/JPG (sin DICOM). Con ~7,4 GB para Docker no caben dos copias de los modelos, por eso
  los scripts pesados pausan el ai-service.

---

## Ética, privacidad y licencias

- **Uso académico, decisión humana.** El sistema no reemplaza el juicio clínico. El paciente **nunca** ve resultados de
  IA sin la firma del médico y solo accede a sus propios datos (controlado en el backend). El PDF lleva el aviso
  "Informe preliminar asistido por IA, validado por el médico".
- **Protección de datos personales (Ley N.° 29733, Perú, y su reglamento D.S. 016-2024-JUS).** En un uso real los datos
  de salud son *datos sensibles*: requieren consentimiento expreso, finalidad determinada, medidas de seguridad y
  registro del banco de datos ante la ANPD. El prototipo aplica minimización (las imágenes se re-codifican sin
  metadatos), control de acceso por rol, auditoría de cada lectura, edición, firma y descarga, contraseñas con bcrypt,
  límite de intentos de login y servicios internos no expuestos. Solo usa datos ficticios y un dataset público
  desidentificado.
- **Sesgos:** datos de un único hospital estadounidense, sin edad y con sexo incompleto; poblaciones, equipos y
  prevalencias del contexto local pueden diferir. Las métricas por subgrupo están en `reports/metrics.md`.
- **ODS 3 (Salud y bienestar):** el objetivo es reducir el tiempo de reporte y priorizar estudios críticos en
  consultorios con poco acceso a radiólogos, siempre con el médico como responsable.
- **Licencias:** código bajo **MIT** ([`LICENSE`](LICENSE)). Datos Open-I bajo **CC BY-ND 4.0** (las imágenes no se
  redistribuyen modificadas). Cajas de validación de NIH ChestX-ray14 (NIH Clinical Center, uso libre con cita).
  BiomedCLIP (MIT), multilingual-e5-small (MIT), Qwen2.5 (licencia de Qwen) se descargan en tiempo de ejecución.
