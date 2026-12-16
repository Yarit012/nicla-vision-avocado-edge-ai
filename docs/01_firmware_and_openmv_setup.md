# 01 — Firmware, bootloader y OpenMV

## Objetivo

Antes de entrenar modelos, la prioridad fue comprobar que la Nicla Vision podía:

1. compilar y recibir sketches desde Arduino IDE;
2. entrar correctamente en DFU;
3. actualizar/gestionar el bootloader STM32H747;
4. ejecutar firmware OpenMV;
5. exponer cámara y REPL MicroPython de forma estable.

## Arduino IDE y bootloader

El entorno observado usó el core:

```text
Arduino Mbed OS Nicla Boards
mbed_nicla 4.6.0
```

Se cargó el ejemplo oficial:

```text
File > Examples > STM32H747_System > STM32H747_manageBootloader
```

La salida mostró warnings de compilación del ejemplo oficial, entre ellos comparación signed/unsigned y una ruta de `bool waitResponse()` sin retorno explícito. No impidieron la compilación ni la carga.

La parte crítica del log fue:

```text
Opening DFU capable USB device...
Device ID 2341:035f
...
Download 100%
File downloaded successfully
```

Esto confirmó que el flujo USB/DFU era funcional. El warning posterior de `Invalid DFU suffix signature` no anuló la descarga completada.

Arduino también recomienda este ejemplo para actualizar el bootloader de Nicla Vision:

https://docs.arduino.cc/tutorials/nicla-vision/user-manual

## Prueba mínima de ejecución

Después se cargó un sketch mínimo con `Serial.println("Test OK")`. La aparición repetida de `Test OK` confirmó:

- compilación correcta;
- carga correcta;
- ejecución correcta;
- comunicación serie correcta.

## Paso a OpenMV

Al conectar inicialmente desde OpenMV apareció:

```text
Error: Acceso denegado
```

La causa práctica fue la coexistencia con Arduino/puerto serie y el hecho de que la placa todavía estaba en el flujo Arduino. Se cerró Arduino/Serial Monitor, se reconectó la placa y se inició el flujo DFU desde OpenMV.

OpenMV informó:

```text
¡Actualización de firmware DFU completa!
```

Después de la actualización la cámara y los ejemplos oficiales comenzaron a funcionar.

El entorno funcional observado en la placa fue:

```text
OpenMV v5.0.0
MicroPython v1.28.0-49
Arduino Nicla Vision with STM32H747
```

## Por qué se usa OpenMV

OpenMV aporta:

- acceso directo a la cámara GC2145;
- MicroPython orientado a visión embebida;
- primitivas de visión clásica (`find_blobs`, dibujo, frame buffer);
- el módulo `ml` para TensorFlow Lite;
- preprocesamiento automático de imágenes para el tensor de entrada;
- postprocesadores para familias como FOMO.

Referencia de inicio oficial:

https://docs.arduino.cc/tutorials/nicla-vision/getting-started/

## Memoria relevante

OpenMV documenta para Nicla Vision:

- 1 MB de SRAM interna;
- `/flash`: filesystem FAT lectura/escritura;
- `/rom`: ROMFS memory-mapped para modelos y recursos.

Referencia:

https://docs.openmv.io/dev/openmvcam/quickref/arduino-nicla-vision.html

Esta limitación de SRAM condicionó completamente la selección del modelo final.
