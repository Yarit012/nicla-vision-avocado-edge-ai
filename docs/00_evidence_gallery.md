# Evidencia visual del desarrollo

Estas capturas corresponden a hitos reales observados durante la implementación.

## 1. OpenMV no podía tomar el puerto inicialmente

![OpenMV access denied](assets/01_openmv_access_denied.png)

## 2. Firmware DFU actualizado correctamente

![DFU complete](assets/02_openmv_dfu_complete.png)

## 3. Dataset inicial en OpenMV

![Dataset classes](assets/03_dataset_classes.png)

## 4. Error por ejecutar un script OpenMV desde CPython/VS Code

![Wrong runtime CSI](assets/04_wrong_runtime_csi.png)

El módulo `csi` pertenece al entorno OpenMV/MicroPython y no existe como módulo estándar en Python de escritorio.

## 5. Error `Failed to allocate tensors`

![Failed to allocate tensors](assets/05_failed_allocate_tensors.png)

Este error motivó el análisis de memoria/compatibilidad y la reconversión del modelo ligero.

## 6. Error de API `tuple object is not callable`

![Tuple error](assets/06_tuple_object_error.png)

Se corrigió usando `blob.rect` y `blob.area` como atributos.

## 7. Configuración inicial de FOMO en Edge Impulse

![FOMO impulse setup](assets/07_fomo_impulse_setup.png)

La captura muestra entrada 96×96, bloque `Image` y `Object Detection`; el mapeo de clases todavía requería normalización.
