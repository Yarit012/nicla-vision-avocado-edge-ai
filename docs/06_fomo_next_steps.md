# 06 — FOMO: siguiente fase de detección real

## Por qué FOMO

FOMO (Fast Objects More Objects) es un detector orientado a microcontroladores. OpenMV incluye un postprocesador específico para modelos FOMO:

```python
from ml.postprocessing.edgeimpulse import Fomo
```

El postprocesador devuelve por clase detecciones del tipo:

```text
((x, y, w, h), score)
```

Referencia:

https://docs.openmv.io/dev/library/omv.ml.postprocessing.edgeimpulse.html

## Dataset elegido

Se seleccionó un dataset público de object detection en Roboflow Universe:

- nombre: Avocados Detection;
- imágenes: 220;
- clases: `ripe`, `over-ripe`, `unripe`;
- licencia: CC BY 4.0;
- URL: https://universe.roboflow.com/avocados/avocados-detection

La ventaja frente a Fruits-360 es que estas imágenes ya poseen anotaciones de detección/bounding boxes.

## Formato descargado

Se descargó en formato YOLO con estructura:

```text
train/
  images/
  labels/
valid/
  images/
  labels/
test/
  images/
  labels/
data.yaml
```

## Problema encontrado al importar

En Edge Impulse, el impulse mostró:

```text
Output features
4 (0, 1, 2, aguacate)
```

Esto indica que los IDs YOLO y una etiqueta adicional quedaron interpretados como cuatro clases distintas.

Para la primera versión FOMO se desea una sola clase:

```text
aguacate
```

Por eso se preparó un script que cambia el primer campo de todas las anotaciones YOLO a `0` y genera un nuevo `data.yaml` con:

```yaml
nc: 1
names:
  0: aguacate
```

Código:

[`src/fomo/prepare_dataset_single_class.py`](../src/fomo/prepare_dataset_single_class.py)

## Configuración propuesta en Edge Impulse

```text
Image width: 96
Image height: 96
Resize mode: Squash
Processing block: Image
Learning block: Object Detection / FOMO
```

## Estado

Aún no se ha confirmado:

- entrenamiento FOMO final;
- métricas FOMO;
- exportación OpenMV Library;
- inferencia FOMO final en la Nicla.

Por tanto, cualquier script FOMO de este repositorio está marcado como **template / experimental** hasta completar esa validación.
