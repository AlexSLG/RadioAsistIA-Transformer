# Métricas de evaluación — RadioAsist IA

Fecha: 2026-12-04 05:59 · dispositivo: `cpu` · modelo de visión: `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` · LLM: `qwen2.5:1.5b-instruct` · configuración v4 · semilla 42

Conjunto de prueba: casos de Open-I (subconjunto de Hugging Face) separados por hash y **nunca indexados** en el RAG.
Prototipo académico: estas cifras no constituyen validación clínica.

## 1. Clasificación de hallazgos (n = 400)

| Modo | AUC macro | F1 macro | Precisión macro | Sensibilidad macro |
|---|---|---|---|---|
| Zero-shot (BiomedCLIP) | 0.723 | 0.280 | 0.227 | 0.396 |
| Zero-shot + RAG (kNN, fusión) | 0.754 | 0.307 | 0.383 | 0.337 |

Por hallazgo (umbral = 'presente' de la configuración activa):

| Hallazgo | Positivos | Umbral | AUC ZS | AUC ZS+RAG | F1 ZS | F1 ZS+RAG | TP/FP/FN/TN (ZS+RAG) |
|---|---|---|---|---|---|---|---|
| Sin hallazgos patológicos | 147 | 0.39 | 0.718 | 0.759 | 0.629 | 0.629 | 122/119/25/134 |
| Cardiomegalia | 35 | 0.34 | 0.830 | 0.844 | 0.404 | 0.453 | 17/23/18/342 |
| Derrame pleural | 13 | 0.24 | 0.848 | 0.852 | 0.273 | 0.370 | 5/9/8/378 |
| Consolidación / neumonía | 22 | 0.29 | 0.856 | 0.868 | 0.328 | 0.400 | 8/10/14/368 |
| Neumotórax | 3 | 0.55 | 0.479 | 0.473 | 0.000 | 0.000 | 0/0/3/397 |
| Atelectasia | 34 | 0.19 | 0.458 | 0.637 | 0.140 | 0.267 | 12/44/22/322 |
| Nódulo / masa pulmonar | 12 | 0.17 | 0.657 | 0.647 | 0.115 | 0.138 | 2/15/10/373 |
| Edema pulmonar | 9 | 0.5 | 0.936 | 0.956 | 0.353 | 0.200 | 1/0/8/391 |

Gráficos: `reports/roc_curves.png` y `reports/confusion.png`.

## 2. Calidad del informe frente al informe real (n = 30, en inglés)

| Variante | BLEU-4 | ROUGE-L | BERTScore F1 | Informes por LLM / plantilla |
|---|---|---|---|---|
| Plantilla (sin LLM, sin RAG) | 0.007 | 0.134 | 0.769 | 0 / 30 |
| LLM sin RAG | 0.000 | 0.044 | 0.682 | 30 / 0 |
| LLM con RAG (casos + conocimiento) | 0.011 | 0.108 | 0.734 | 26 / 4 |

BERTScore con `distilbert-base-uncased`. Tiempo medio del LLM por informe: 16.4 s.
Las métricas de texto miden solapamiento con un único informe de referencia; no miden corrección clínica.

## 3. Mapas de calor

IoU con cajas de referencia: **N/A**. El subconjunto Open-I usado no incluye cajas delimitadoras; con un conjunto
que las tenga (p. ej. NIH ChestX-ray14 BBox o VinDr-CXR) el script puede extenderse para calcularla.

## 4. Tiempos y memoria (n = 10, análisis completo con mapas e informe)

| Etapa | Media (ms) | p95 (ms) |
|---|---|---|
| imagen_ms | 298 | 450 |
| rag_casos_ms | 96 | 194 |
| mapas_ms | 856 | 3212 |
| rag_conocimiento_ms | 197 | 702 |
| informe_ms | 13260 | 19668 |
| total_ms | 14708 | 20073 |

Embedding de imagen (media): 246 ms · búsqueda + puntaje RAG (media): 42 ms.
Memoria máxima del proceso de evaluación (RSS): 2077 MB.
El LLM se ejecuta en el contenedor de Ollama y su memoria no se incluye aquí.
