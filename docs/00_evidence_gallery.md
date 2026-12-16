# Evidencia del desarrollo

Esta sección resume los hitos observados durante la implementación. Las capturas originales formaron parte de la sesión de desarrollo, pero el repositorio conserva aquí la evidencia técnica reproducible en forma de logs, errores y resultados confirmados.

## 1. OpenMV no podía tomar el puerto inicialmente

Mensaje observado:

```text
Error: Acceso denegado
```

Se resolvió cerrando Arduino IDE / Serial Monitor, reconectando la Nicla y completando el flujo DFU/OpenMV.

## 2. Firmware DFU actualizado correctamente

Log observado:

```text
Opening DFU capable USB device...
Device ID 2341:035f
Download 100%
File downloaded successfully
```

OpenMV informó posteriormente:

```text
¡Actualización de firmware DFU completa!
```

## 3. Dataset inicial

Se trabajó con carpetas OpenMV:

```text
aguacate.class/
unknown.class/
banana.class/
manzana.class/
```

La primera fase funcional usó únicamente `aguacate` y `unknown`.

## 4. Error por ejecutar un script OpenMV desde CPython/VS Code

```text
ModuleNotFoundError: No module named 'csi'
```

El módulo `csi` pertenece a OpenMV/MicroPython y no al Python de escritorio.

## 5. Error de memoria / tensores

Durante el despliegue se observaron:

```text
MemoryError: Out of memory
```

y:

```text
ValueError: Failed to allocate tensors
```

Esto llevó a abandonar MobileNetV2 para la placa y diseñar una CNN ligera de 64×64, además de ajustar la cuantización para compatibilidad con OpenMV.

## 6. Modelo ligero cargado correctamente

Salida confirmada:

```text
MODELO CARGADO
Labels: ['aguacate\r', 'unknown\r']
Input: ((1, 64, 64, 3),)
Output: ((1, 2),)
RAM: 22624
```

## 7. Error de API en bounding box

Error observado:

```text
TypeError: 'tuple' object isn't callable
```

Se corrigió reemplazando:

```python
blob.rect()
blob.area()
```

por:

```python
blob.rect
blob.area
```

La localización híbrida funcionó después de este cambio.

## 8. Configuración FOMO

La configuración preparada en Edge Impulse fue:

```text
Image width: 96
Image height: 96
Resize mode: Squash
Processing block: Image
Learning block: Object Detection / FOMO
```

Durante la importación apareció:

```text
Output features
4 (0, 1, 2, aguacate)
```

Por eso se creó `src/fomo/prepare_dataset_single_class.py` para fusionar las clases YOLO originales en una sola clase `aguacate`.
