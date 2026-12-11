# Métricas de evaluación — RadioAsist IA (Sprint 3, versión final)

Fecha: 2026-12-11 04:46 · dispositivo: `cpu` · visión: `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` (congelado) · LLM: `qwen2.5:1.5b-instruct` · configuración v7 · semilla 42

**Conjunto de prueba:** los mismos 400 estudios de Open-I de la línea base (`data/splits.json`), nunca indexados en el RAG, nunca usados para entrenar ni para elegir umbrales o pesos. Umbrales, pesos del ensamble y parada temprana se eligieron en **validación**.

Prototipo académico: estas cifras no constituyen validación clínica. Las etiquetas de referencia son débiles (MeSH/Problems de Open-I).

## Modelo base frente a ajustado frente a alternativo

| Modelo | AUC macro | IC 95 % | F1 macro | IC 95 % | Precisión | Sensibilidad |
|---|---|---|---|---|---|---|
| Base · zero-shot BiomedCLIP | 0.723 | [0.672, 0.777] | 0.244 | [0.184, 0.304] | 0.235 | 0.327 |
| Base + RAG (votos kNN) | 0.752 | [0.704, 0.808] | 0.346 | [0.262, 0.415] | 0.317 | 0.419 |
| Ajustado A · linear probe (lineal) | 0.808 | [0.748, 0.857] | 0.376 | [0.273, 0.463] | 0.379 | 0.426 |
| Ajustado B · linear probe (MLP) | 0.840 | [0.800, 0.878] | 0.440 | [0.328, 0.529] | 0.439 | 0.489 |
| Alternativo · ensamble ZS + RAG + probe **(desplegado)** | 0.841 | [0.801, 0.878] | 0.438 | [0.336, 0.525] | 0.390 | 0.530 |

IC 95 %: bootstrap percentil con 1000 réplicas (remuestreo de estudios). Gráficos: `roc_curves.png`, `model_comparison.png`, `confusion.png`.

Pesos del ensamble (elegidos en validación): zero-shot 0.0, RAG 0.2, probe 0.8. Pesos de Base + RAG: {'w_rag': 0.6, 'w_probe': 0.0, 'w_zero_shot': 0.4}.

### AUC por hallazgo

| Hallazgo | Positivos | zero_shot | zero_shot_rag | probe_linear | probe_mlp | ensemble |
|---|---|---|---|---|---|---|
| Sin hallazgos patológicos | 147 | 0.718 | 0.747 | 0.782 | 0.783 | 0.783 |
| Cardiomegalia | 35 | 0.830 | 0.847 | 0.841 | 0.851 | 0.853 |
| Derrame pleural | 13 | 0.848 | 0.845 | 0.820 | 0.895 | 0.894 |
| Consolidación / neumonía | 22 | 0.856 | 0.865 | 0.880 | 0.880 | 0.879 |
| Neumotórax | 3 | 0.479 | 0.471 | 0.797 | 0.846 | 0.843 |
| Atelectasia | 34 | 0.458 | 0.660 | 0.743 | 0.809 | 0.810 |
| Nódulo / masa pulmonar | 12 | 0.657 | 0.628 | 0.643 | 0.707 | 0.710 |
| Edema pulmonar | 9 | 0.936 | 0.952 | 0.960 | 0.951 | 0.952 |

### F1 / precisión / sensibilidad por hallazgo (modelo desplegado, umbral de validación)

| Hallazgo | Umbral | F1 | Precisión | Sensibilidad | TP/FP/FN/TN |
|---|---|---|---|---|---|
| Sin hallazgos patológicos | 0.4064 | 0.667 | 0.530 | 0.898 | 132/117/15/136 |
| Cardiomegalia | 0.5438 | 0.420 | 0.298 | 0.714 | 25/59/10/306 |
| Derrame pleural | 0.6884 | 0.538 | 0.538 | 0.538 | 7/6/6/381 |
| Consolidación / neumonía | 0.6862 | 0.488 | 0.526 | 0.455 | 10/9/12/369 |
| Neumotórax | 0.3426 | 0.333 | 0.333 | 0.333 | 1/2/2/395 |
| Atelectasia | 0.4947 | 0.352 | 0.281 | 0.471 | 16/41/18/325 |
| Nódulo / masa pulmonar | 0.5045 | 0.160 | 0.154 | 0.167 | 2/11/10/377 |
| Edema pulmonar | 0.6033 | 0.545 | 0.462 | 0.667 | 6/7/3/384 |

## Linear probe (entrenamiento en CPU)

Entrenamiento n=2703, validación n=477. Cabeza seleccionada para `probe_v1.pt`: **mlp** (mayor AUC macro de validación).

| Cabeza | Mejor época / ejecutadas | AUC macro val | F1 macro val | Hiperparámetros |
|---|---|---|---|---|
| linear | 52 / 77 | 0.800 | 0.432 | lr 0.001, weight decay 0.5, lote 128, paciencia 25 |
| mlp | 6 / 31 | 0.812 | 0.447 | lr 0.0003, weight decay 0.1, oculta 256, dropout 0.3, lote 128, paciencia 25 |

Sobreajuste controlado (`overfitting.png`, MLP 300 épocas sin parada temprana): sin regularización la pérdida de entrenamiento baja a 0.0058 mientras la de validación sube de 0.7638 (mínimo) a 4.8518; con dropout + weight decay termina en 2.9276 (mínimo 0.7569). Curvas por época: `learning_curves.png` y TensorBoard (`reports/tensorboard/`).

Curva de tamaño de datos (`data_size_curve.png`, AUC macro de validación):

| Fracción | n | linear | mlp |
|---|---|---|---|
| 10 % | 270 | 0.773 | 0.712 |
| 25 % | 675 | 0.782 | 0.750 |
| 50 % | 1351 | 0.790 | 0.800 |
| 100 % | 2703 | 0.806 | 0.805 |

## Sesgo por subgrupo

Open-I no publica sexo ni edad como campos. El sexo se extrajo del texto de *indication* (p. ej. «XXXX-year-old male»); la edad está anonimizada (XXXX), por lo que **no se puede evaluar por edad**.

| Subgrupo | n | AUC macro | F1 macro | Sensibilidad macro |
|---|---|---|---|---|
| Mujer | 70 | 0.824 | 0.451 | 0.623 |
| Varón | 39 | 0.849 | 0.336 | 0.363 |
| No consta | 291 | 0.834 | 0.402 | 0.512 |

Diferencias pequeñas con n reducido no son concluyentes (los IC se solapan); se reporta por transparencia.

## Calidad del informe frente al informe real (E2, n = 30, en inglés)

Los tres generadores reciben los mismos hallazgos (modo desplegado); cambia la redacción y el contexto.

| Variante | BLEU-4 | ROUGE-L | BERTScore F1 | Informes LLM / plantilla |
|---|---|---|---|---|
| Plantilla (sin LLM, sin RAG) | 0.024 | 0.178 | 0.810 | 0 / 30 |
| LLM sin RAG | 0.019 | 0.156 | 0.780 | 30 / 0 |
| LLM con RAG (casos + conocimiento, few-shot) | 0.038 | 0.216 | 0.822 | 30 / 0 |

BERTScore con `distilbert-base-uncased`. Tiempo medio del LLM por informe: 9.3 s.
Las métricas de texto miden solapamiento con un único informe de referencia; no miden corrección clínica.

Línea base (Sprint 2, prompt anterior): LLM con RAG ROUGE-L 0.108, BERTScore 0.734.

## Mapas de calor: IoU y pointing game

No evaluado: Open-I no trae cajas delimitadoras y la evaluación externa con NIH ChestX-ray14 BBox no se ejecutó (ver `scripts/heatmap_iou.py`).

## Latencia por etapa y memoria (n = 10, análisis completo con mapas e informe LLM)

| Etapa | Media (ms) | p95 (ms) |
|---|---|---|
| imagen_ms | 305 | 637 |
| rag_casos_ms | 79 | 153 |
| mapas_ms | 1148 | 3296 |
| rag_conocimiento_ms | 108 | 333 |
| informe_ms | 13690 | 28658 |
| total_ms | 15331 | 33048 |

Modo de redacción en estas corridas: {'llm': 10}. Inferencia de las 3 fuentes sobre el embedding: 263.4 ms por estudio (lote).
Memoria máxima del proceso de evaluación (RSS): 3312 MB. El LLM corre en el contenedor de Ollama y su memoria no se incluye.

## Análisis de errores

Ver `reports/errors/README.md` (hasta 3 FP y 3 FN por hallazgo con mapa de calor).
