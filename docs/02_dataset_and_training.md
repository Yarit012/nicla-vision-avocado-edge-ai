# 02 — Dataset y entrenamiento

## Dataset propio inicial

El primer objetivo fue clasificación binaria:

```text
aguacate
unknown
```

La clase `aguacate` se capturó principalmente con la propia Nicla Vision. Se llegó aproximadamente a 85–90 imágenes de aguacate antes de entrenar.

Para `unknown` se combinaron:

- escenas capturadas con la cámara;
- objetos cotidianos;
- fondos;
- objetos verdes y oscuros;
- imágenes externas descargadas automáticamente.

La intención de incluir objetos verdes fue evitar una regla trivial del tipo:

```text
verde = aguacate
```

## Problema de dominio

La primera versión funcionó, pero quedó sesgada por:

- un número reducido de aguacates físicos;
- fondos repetidos;
- iluminación repetida;
- diferencias entre imágenes tomadas por Nicla e imágenes de Internet.

Una accuracy alta en validación no equivale automáticamente a robustez en condiciones reales.

## Baseline con transferencia de aprendizaje

Se eligió MobileNetV2 por:

- estar diseñada para eficiencia relativa;
- aprovechar características visuales preentrenadas;
- funcionar bien con datasets pequeños mediante transfer learning;
- permitir exportación a TensorFlow Lite.

Configuración:

```text
Input: 96x96x3
Base: MobileNetV2
alpha: 0.35
include_top: False
weights: imagenet
head: GlobalAveragePooling + Dropout + Dense(2, softmax)
```

Se congeló la base MobileNetV2 y se entrenó la cabeza para `aguacate` vs `unknown`.

Resultado:

```text
Validation accuracy: 97.14%
```

Matriz:

```text
               PREDICCION
             AGUACATE  UNKNOWN
AGUACATE           14        0
UNKNOWN             1       20
```

Este modelo fue validado también con webcam en PC.

## Por qué no se mantuvo MobileNetV2 en la Nicla

Aunque era preciso, el runtime embebido necesita reservar memoria para activaciones y tensores intermedios. En OpenMV se produjo:

```text
MemoryError: Out of memory
```

y posteriormente:

```text
ValueError: Failed to allocate tensors
```

El cuello de botella no era solo el tamaño del archivo `.tflite`, sino la **tensor arena** requerida durante inferencia.

## CNN ligera

Para reducir memoria se diseñó una red propia:

```text
64x64x3
  ↓
Conv2D(8, stride=2)
  ↓
Conv2D(16, stride=2)
  ↓
Conv2D(24, stride=2)
  ↓
GlobalAveragePooling2D
  ↓
Dense(2, softmax)
```

Se sacrificó parte de la accuracy para obtener un modelo desplegable.

Resultado:

```text
Accuracy: 89.19%
TFLite INT8: 10.06 KB
```

Esto ilustra el trade-off principal del proyecto:

```text
máxima accuracy en PC  !=  mejor modelo para microcontrolador
```

El objetivo embebido es encontrar un balance entre precisión, memoria, latencia y compatibilidad.
