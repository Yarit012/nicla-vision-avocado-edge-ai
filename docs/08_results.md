# 08 — Resultados y comparación de versiones

## Baseline 1 — MobileNetV2

### Configuración

```text
Input: 96x96 RGB
Backbone: MobileNetV2 alpha 0.35
Transfer learning: sí
Clases: 2
```

### Resultado

```text
Validation loss: 0.0961
Validation accuracy: 97.14%
```

Matriz de confusión:

```text
               PREDICCION
             AGUACATE  UNKNOWN
AGUACATE           14        0
UNKNOWN             1       20
```

Muy buen baseline para PC, pero no desplegable de forma práctica en la Nicla con la configuración utilizada.

## Baseline 2 — CNN ligera INT8

### Arquitectura

```text
64x64x3
Conv2D 8
Conv2D 16
Conv2D 24
GlobalAveragePooling
Dense 2
```

### Resultado

```text
Accuracy final: 89.19%
Tamaño TFLite: 10.06 KB
```

Tensor interface:

```text
Input:  [1 64 64 3], int8, q=(1.0, -128)
Output: [1 2],       int8, q=(0.00390625, -128)
```

Tras la reconversión compatible:

```text
MODELO CARGADO
Input: ((1, 64, 64, 3),)
Output: ((1, 2),)
RAM: 22624
```

Menor accuracy, pero cumple el requisito fundamental: **correr en la Nicla Vision**.

## Bounding box híbrido

Estado: funcional.

```text
LAB threshold -> find_blobs -> candidate box -> CNN confirmation
```

Ventaja: bajo costo. Desventaja: depende del color y no es un detector aprendido.

## FOMO

Estado: WIP. Objetivo: reemplazar la localización por color con detección neuronal y mantener un footprint apto para microcontrolador.
