# 04 — Despliegue en Nicla Vision

## Archivos finales funcionales

```text
aguacate_ligero_openmv.tflite
aguacate_ligero_openmv.txt
```

El `.txt` contiene:

```text
aguacate
unknown
```

OpenMV intenta cargar automáticamente un archivo `.txt` con el mismo basename del modelo como lista de etiquetas.

Referencia: https://docs.openmv.io/v5.0.1/openmvcam/tutorial/ml/ml-module/loading-a-model.html

## `/flash` vs `/rom`

### `/flash`
- lectura/escritura;
- aparece como unidad USB;
- cómodo para iteración rápida;
- suficiente para el modelo final de ~10 KB.

### `/rom`
- ROMFS read-only;
- memory-mapped;
- útil para modelos grandes porque evita copiar pesos completos a RAM.

Referencia: https://docs.openmv.io/dev/reference/romfs.html

Durante el proyecto, el editor ROMFS no siempre respondió correctamente desde el IDE, por lo que la versión ligera se validó desde `/flash`.

## Prueba de carga confirmada

```python
import ml

model = ml.Model('/flash/aguacate_ligero_openmv.tflite')

print('MODELO CARGADO')
print('Labels:', model.labels)
print('Input:', model.input_shape)
print('Output:', model.output_shape)
print('RAM:', model.ram)
```

Salida observada:

```text
MODELO CARGADO
Labels: ['aguacate\r', 'unknown\r']
Input: ((1, 64, 64, 3),)
Output: ((1, 2),)
RAM: 22624
```

## Inferencia en vivo

El script funcional está en:

[`src/openmv/classify_live.py`](../src/openmv/classify_live.py)

Flujo:

```text
GC2145 frame
  ↓
ml.Model.predict([img])
  ↓
[score_aguacate, score_unknown]
  ↓
threshold / argmax
  ↓
texto sobre el frame
```

OpenMV se encarga de adaptar la imagen al tensor 64×64×3 y de la cuantización necesaria.

## Validación funcional

La clasificación en la Nicla fue confirmada visualmente. Se observó que el modelo estaba sesgado hacia las imágenes de entrenamiento, por lo que la siguiente iteración debe ampliar diversidad antes de tomar las métricas como definitivas.
