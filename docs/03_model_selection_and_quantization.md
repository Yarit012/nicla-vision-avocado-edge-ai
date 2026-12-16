# 03 — Selección del modelo, tensores y cuantización

## ¿Por qué TensorFlow/Keras?

Se utilizó TensorFlow/Keras como framework de entrenamiento porque permite construir rápidamente CNN, usar transferencia de aprendizaje, medir loss/accuracy, producir matrices de confusión y convertir directamente a TensorFlow Lite.

## ¿Por qué TensorFlow Lite?

OpenMV ejecuta modelos TensorFlow Lite mediante su módulo `ml`. En Nicla Vision el backend de inferencia es TensorFlow Lite Micro (TFLM), con kernels ARM/CMSIS-NN cuando existen.

Referencia: https://docs.openmv.io/v5.0.1/openmvcam/tutorial/ml/pipeline/anatomy-of-predict.html

## Por qué INT8

La versión desplegable usa cuantización entera completa:

```python
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_dataset
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8
```

Ventajas:

- menor tamaño de modelo;
- menor ancho de banda de memoria;
- operaciones eficientes en Cortex-M;
- buena compatibilidad con TFLM/CMSIS-NN.

## Tensor de entrada y salida observado

```text
Input shape: [1, 64, 64, 3]
Input dtype: int8
Input quantization: (1.0, -128)

Output shape: [1, 2]
Output dtype: int8
Output quantization: (0.00390625, -128)
```

OpenMV puede recibir directamente un `image.Image` RGB565 y convertirlo al tensor esperado, haciendo crop/resize, conversión de color y cuantización según el modelo.

## Problema de compatibilidad per-channel

La primera conversión del modelo ligero produjo un archivo de solo ~10 KB, pero OpenMV devolvió:

```text
ValueError: Failed to allocate tensors
```

La solución práctica fue reconvertir deshabilitando cuantización per-channel para las capas Dense:

```python
converter._experimental_disable_per_channel_quantization_for_dense_layers = True
```

Después de esta reconversión:

```text
MODELO CARGADO
Labels: ['aguacate\r', 'unknown\r']
Input: ((1, 64, 64, 3),)
Output: ((1, 2),)
RAM: 22624
```

La etiqueta contenía `\r` por line endings de Windows; en los scripts se corrige con `.strip()`.

### Importante

El atributo `_experimental_disable_per_channel_quantization_for_dense_layers` es una API experimental/privada de TensorFlow. Debe considerarse un workaround de compatibilidad y volver a validarse si cambia TensorFlow u OpenMV.

## Por qué 64×64

Se redujo de 96×96 a 64×64 para disminuir activaciones intermedias, tensor arena, costo de convoluciones y latencia. Para una tarea binaria simple, 64×64 fue suficiente para una primera versión embebida.
