# Calibración de umbrales (validación interna sobre el índice, leave-one-out)

Fecha: 2026-12-04 05:17 · casos de validación: 800 · semilla 42
Peso RAG elegido: **0.6** (AUC macro por peso: 0.0: 0.761, 0.2: 0.770, 0.4: 0.775, 0.5: 0.776, 0.6: 0.776, 0.8: 0.772, 1.0: 0.704)

| Hallazgo | Positivos | Umbral presente | F1 | Umbral dudoso | Sensibilidad (dudoso) |
|---|---|---|---|---|---|
| Sin hallazgos patológicos | 281 | 0.39 | 0.584 | 0.29 | 0.93 |
| Cardiomegalia | 74 | 0.34 | 0.517 | 0.20 | 0.65 |
| Derrame pleural | 22 | 0.24 | 0.462 | 0.14 | 0.59 |
| Consolidación / neumonía | 32 | 0.29 | 0.373 | 0.17 | 0.50 |
| Neumotórax | 5 | 0.55 (sin cambio: < 15 positivos) | — | 0.38 | — |
| Atelectasia | 69 | 0.19 | 0.281 | 0.11 | 0.57 |
| Nódulo / masa pulmonar | 23 | 0.17 | 0.143 | 0.10 | 0.30 |
| Edema pulmonar | 12 | 0.5 (sin cambio: < 15 positivos) | — | 0.32 | — |

Estos umbrales se guardan como una nueva versión de `model_config` (el Administrador puede ajustarlos o revertirlos).
No se entrena ni se modifica ningún peso de los modelos: solo se eligen puntos de decisión.
