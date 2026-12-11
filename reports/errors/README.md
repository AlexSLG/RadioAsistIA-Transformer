# Análisis de errores (conjunto de prueba)

Modelo: Alternativo · ensamble ZS + RAG + probe. Hasta 3 falsos positivos (mayor probabilidad entre negativos) y 3 falsos negativos (menor probabilidad entre positivos) por hallazgo, con su mapa de calor.

| Hallazgo | Falsos positivos (uid Open-I) | Falsos negativos (uid Open-I) | Figura |
|---|---|---|---|
| Sin hallazgos patológicos | 1069, 1036, 122 | 2145, 1518, 287 | [normal.png](normal.png) |
| Cardiomegalia | 28, 2483, 486 | 619, 1935, 1664 | [cardiomegalia.png](cardiomegalia.png) |
| Derrame pleural | 825, 1173, 28 | 18, 1792, 546 | [derrame_pleural.png](derrame_pleural.png) |
| Consolidación / neumonía | 3245, 2268, 2616 | 3064, 292, 343 | [consolidacion_neumonia.png](consolidacion_neumonia.png) |
| Neumotórax | 1535, 812 | 91, 1339 | [neumotorax.png](neumotorax.png) |
| Atelectasia | 1649, 2616, 57 | 1094, 1017, 216 | [atelectasia.png](atelectasia.png) |
| Nódulo / masa pulmonar | 1944, 218, 1029 | 2180, 1640, 607 | [nodulo_masa.png](nodulo_masa.png) |
| Edema pulmonar | 2301, 2268, 216 | 343, 1807, 1112 | [edema.png](edema.png) |

Las etiquetas de referencia son débiles (MeSH/Problems de Open-I): parte de los «errores» pueden ser
discrepancias de etiquetado (p. ej. hallazgos crónicos o mínimos no codificados).
