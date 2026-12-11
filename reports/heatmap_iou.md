# Validación de mapas de calor con cajas de radiólogo

Dataset: NIH ChestX-ray14 · BBox_List_2017 (alkzar90/NIH-Chest-X-ray-dataset). Estado: **completo**.

150 cajas en 148 imágenes (máx. 25 por hallazgo, semilla fija). Caja del mapa: mayor componente del mapa ≥ 0.55 × máximo (igual que la interfaz). Pointing game: el máximo del mapa cae dentro de la caja.

| Hallazgo | n | IoU Grad-CAM | IoU patch_sim | IoU ≥ 0,1 Grad-CAM | Pointing Grad-CAM | Pointing patch_sim |
|---|---|---|---|---|---|---|
| atelectasia | 25 | 0.147 | 0.030 | 36% | 24% | 4% |
| cardiomegalia | 25 | 0.139 | 0.131 | 60% | 76% | 32% |
| consolidacion_neumonia | 25 | 0.207 | 0.060 | 52% | 68% | 16% |
| derrame_pleural | 25 | 0.117 | 0.008 | 44% | 36% | 0% |
| neumotorax | 25 | 0.019 | 0.036 | 8% | 4% | 8% |
| nodulo_masa | 25 | 0.113 | 0.008 | 24% | 24% | 0% |
| **Global** | 150 | 0.124 | 0.045 | 37% | 39% | 10% |

Línea base (caja centrada fija con 50 % del área): IoU 0.128 · pointing 22%.

Los mapas explican un modelo zero-shot y no son segmentaciones; IoU bajas son esperables. Las cajas NIH son de otro hospital y otro equipo (cambio de dominio respecto de Open-I).
