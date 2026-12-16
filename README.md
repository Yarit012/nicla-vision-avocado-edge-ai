# Nicla Vision Avocado Edge AI

Proyecto de visión embebida con **Arduino Nicla Vision**, **OpenMV**, **TensorFlow/Keras** y **TensorFlow Lite Micro** para reconocer aguacates directamente en el dispositivo y evolucionar desde clasificación binaria hacia detección de objetos con **FOMO**.

> Estado actual: **clasificación funcional en la Nicla Vision** y **localización híbrida funcional** (visión clásica + CNN). La etapa FOMO está preparada como siguiente fase, pero todavía no se ha completado el entrenamiento/despliegue final del detector.

## Objetivo

Construir un pipeline reproducible que permita:

1. configurar correctamente la Nicla Vision y su bootloader;
2. instalar y validar OpenMV;
3. capturar y preparar un dataset;
4. entrenar un clasificador de imágenes;
5. convertirlo a TensorFlow Lite INT8;
6. ejecutarlo localmente en la Nicla Vision;
7. localizar visualmente un aguacate en el frame;
8. evolucionar hacia detección real con FOMO.

## Hardware y entorno utilizado

- Arduino Nicla Vision.
- MCU: STM32H747AII6 (Cortex-M7 + Cortex-M4).
- Cámara: GC2145 2 MP.
- OpenMV firmware observado durante la versión funcional: **OpenMV v5.0.0 / MicroPython v1.28.0-49**.
- Arduino Mbed OS Nicla Boards observado durante la preparación inicial: **mbed_nicla 4.6.0**.
- Python 3.13 en Windows para entrenamiento y conversión.
- TensorFlow/Keras para entrenamiento.
- OpenCV para prueba del clasificador en PC.
- OpenMV `ml.Model` + TensorFlow Lite Micro para inferencia embebida.

## Arquitectura funcional actual

```mermaid
flowchart LR
    A[GC2145 Camera] --> B[OpenMV RGB565 Frame]
    B --> C[Resize / Quantization by ml.Model]
    C --> D[Light CNN INT8 64x64]
    D --> E{Classification}
    E -->|Aguacate| F[AGUACATE + confidence]
    E -->|Other| G[UNKNOWN + confidence]
    B --> H[LAB color blob search]
    H --> I[Candidate rectangle]
    E --> J{CNN confirms avocado?}
    I --> J
    J -->|Yes| K[Draw bounding box + label]
```

La localización actual es **híbrida**: el rectángulo proviene de segmentación por color y la CNN confirma si la escena contiene un aguacate. No es todavía un detector neuronal verdadero.

## Resultados obtenidos

### MobileNetV2 baseline en PC
- Entrada: **96 × 96 × 3**.
- Transfer learning con **MobileNetV2 alpha=0.35**.
- Clases: `aguacate` y `unknown`.
- Accuracy de validación: **97.14%**.
- Matriz observada:

```text
               PREDICCION
             AGUACATE  UNKNOWN
AGUACATE           14        0
UNKNOWN             1       20
```

Funcionó en webcam de PC, pero no resultó adecuado para despliegue directo en la Nicla por restricciones de memoria/tensor arena.

### CNN ligera para Nicla Vision
- Entrada: **64 × 64 × 3**.
- Conv2D 8 → Conv2D 16 → Conv2D 24 → GlobalAveragePooling2D → Dense 2.
- Accuracy de validación: **89.19%**.
- TFLite INT8 inicial: **10.06 KB**.
- Input: `[1,64,64,3]` int8.
- Output: `[1,2]` int8.
- Tras reconversión compatible con OpenMV, `ml.Model(...)` cargó correctamente.
- Tensor arena reportado: **22,624 bytes**.

## ¿Por qué TensorFlow Lite INT8?

TensorFlow/Keras permitió iterar rápidamente entre transferencia de aprendizaje, CNN propia, métricas y exportación. OpenMV ejecuta modelos TFLite mediante TensorFlow Lite Micro. La cuantización INT8 reduce tamaño, ancho de banda y costo computacional. En microcontroladores, el factor crítico no es solo el tamaño del archivo sino la memoria temporal o **tensor arena**.

## Estado FOMO

La siguiente fase usa **FOMO (Fast Objects More Objects)** para reemplazar el enfoque híbrido por detección neuronal real.

Dataset seleccionado:
- Roboflow Universe — *Avocados Detection*.
- 220 imágenes.
- Clases originales: `ripe`, `over-ripe`, `unripe`.
- Licencia: CC BY 4.0.
- Fuente: https://universe.roboflow.com/avocados/avocados-detection

La estrategia es fusionar las tres clases en una sola clase `aguacate`, mantener los bounding boxes YOLO y entrenar FOMO con entrada 96×96.

## Estructura

```text
.
├── README.md
├── STATUS.md
├── CHANGELOG.md
├── requirements.txt
├── docs/
├── src/
│   ├── training/
│   ├── pc/
│   ├── openmv/
│   └── fomo/
├── models/
└── data/
```

## Ejecución rápida

```bash
python src/training/train_transfer_mobilenet.py
python src/training/train_light_cnn.py
python src/training/reconvert_openmv.py
python src/pc/test_webcam.py
```

Para probar el modelo en Nicla, copiar a `/flash`:
```text
aguacate_ligero_openmv.tflite
aguacate_ligero_openmv.txt
```

y cargar con:
```python
import ml
model = ml.Model('/flash/aguacate_ligero_openmv.tflite')
print(model.labels)
print(model.ram)
```

## Limitaciones conocidas

- El dataset propio inicial quedó sesgado hacia el aguacate, iluminación y fondos usados durante captura.
- El clasificador no produce coordenadas del objeto; por eso la caja funcional actual usa segmentación de color.
- La primera conversión INT8 del modelo ligero dio `Failed to allocate tensors`; se resolvió reconvirtiendo y deshabilitando cuantización per-channel en capas Dense para compatibilidad con OpenMV/TFLM.
- FOMO sigue en preparación.

## Autor

Proyecto desarrollado por **Diego Parra** como trabajo de asistencia de investigación.
