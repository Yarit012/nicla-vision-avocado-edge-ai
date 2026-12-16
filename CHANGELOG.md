# Changelog

## 2026-12-16
- Consolidación de documentación técnica y código.
- Separación entre versión funcional y fase experimental FOMO.

## 2026-11-13
- Clasificación embebida funcional en Nicla Vision.
- Localización híbrida funcional mediante `find_blobs()` + CNN.
- Inicio de transición a FOMO con dataset público.

## 2026-11-12
- MobileNetV2 descartado para Nicla por restricciones de memoria.
- CNN ligera 64×64: 89.19%.
- TFLite INT8: 10.06 KB.
- Reconversión compatible con OpenMV.
- Modelo final cargado con `model.ram = 22624`.

## 2026-11-11
- Dataset `aguacate` vs `unknown`.
- MobileNetV2 transfer learning: 97.14%.
- Clasificación funcional con webcam de PC.

## 2026-09-08
- Configuración inicial de Arduino Nicla Vision.
- Verificación/actualización del bootloader STM32H747.
- DFU funcional.
- Instalación de firmware OpenMV y prueba de cámara.
