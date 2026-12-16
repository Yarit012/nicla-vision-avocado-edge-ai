# Estado del proyecto

## Versión funcional confirmada

A diciembre de 2026, el proyecto tiene una versión funcional capaz de:
- ejecutar OpenMV en Arduino Nicla Vision;
- cargar un modelo TensorFlow Lite INT8 desde `/flash`;
- clasificar en vivo entre `aguacate` y `unknown`;
- mostrar la confianza sobre el frame;
- localizar de forma aproximada una región candidata mediante `find_blobs()` y dibujar un rectángulo cuando la CNN confirma aguacate.

## Resultados confirmados

| Etapa | Resultado |
|---|---|
| Bootloader / DFU | Correcto |
| OpenMV firmware | Correcto |
| Captura de cámara | Correcta |
| MobileNetV2 en PC | 97.14% validation accuracy |
| CNN ligera | 89.19% validation accuracy |
| TFLite ligero | 10.06 KB |
| Carga de modelo compatible OpenMV | Correcta |
| Tensor arena reportado | 22,624 bytes |
| Clasificación en Nicla | Funcional |
| Bounding box híbrido | Funcional |
| FOMO | En preparación |

## Pendiente
- entrenamiento final de FOMO;
- despliegue FOMO en Nicla;
- evaluación sistemática de precisión/recall/FPS;
- dataset propio más balanceado y diverso.
