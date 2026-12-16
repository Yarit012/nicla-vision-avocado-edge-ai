# Modelos

Los binarios entrenados no se versionan por defecto en este repositorio.

Artefactos generados durante el proyecto:
- `modelo_aguacate.keras` — baseline MobileNetV2.
- `aguacate_ligero.keras` — CNN ligera.
- `aguacate_ligero_int8.tflite` — primera conversión INT8.
- `aguacate_ligero_openmv.tflite` — reconversión compatible con OpenMV.
- `aguacate_ligero_openmv.txt` — etiquetas.

Resultados confirmados:
- MobileNetV2: 97.14% validation accuracy.
- CNN ligera: 89.19%.
- TFLite ligero: 10.06 KB.
- OpenMV tensor arena: 22,624 bytes.

Los scripts de `src/training/` reproducen el pipeline.
