# 07 — Troubleshooting y lecciones técnicas

## 1. `Error: Acceso denegado` al conectar OpenMV

Arduino IDE/Serial Monitor había usado el puerto de la Nicla y OpenMV no conseguía tomar control.

**Solución práctica:** cerrar Serial Monitor/Arduino IDE, reconectar la Nicla, entrar en DFU/bootloader y completar la instalación del firmware OpenMV.

## 2. `ModuleNotFoundError: No module named 'csi'`

Se ejecutó `dataset_capture_script.py` desde Python de Windows/VS Code. `csi` pertenece al firmware MicroPython/OpenMV, no a CPython.

```text
OpenMV scripts -> OpenMV IDE / Nicla
TensorFlow scripts -> Python en PC
```

## 3. `ImportError: no module named 'pathlib'`

Se intentó ejecutar un script de conversión TensorFlow dentro de la Nicla. `pathlib`, `tensorflow` y `numpy` del pipeline de entrenamiento/conversión se ejecutan en PC. La Nicla solo recibe el `.tflite` y el script MicroPython.

## 4. `MemoryError: Out of memory`

El MobileNetV2 cuantizado era demasiado costoso para la memoria disponible. El tamaño del archivo `.tflite` no representa directamente la RAM necesaria; la inferencia necesita activaciones y tensor arena.

**Solución:** CNN más pequeña y entrada 64×64.

## 5. `ValueError: Failed to allocate tensors` con modelo de ~10 KB

La CNN ligera era diminuta, pero seguía fallando al crear el modelo en OpenMV.

La solución que funcionó fue reconvertir con:

```python
converter._experimental_disable_per_channel_quantization_for_dense_layers = True
```

Después cargó correctamente con:

```text
RAM: 22624
```

Este flag es experimental y debe revisarse al actualizar TensorFlow.

## 6. `TypeError: 'tuple' object isn't callable`

Causa:

```python
blob.rect()
blob.area()
```

Solución:

```python
blob.rect
blob.area
```

## 7. `python` no encontrado en PowerShell

Windows tenía Python instalado pero no agregado al PATH.

Se utilizó explícitamente:

```powershell
& "C:\Users\ALIENWARE\AppData\Local\Programs\Python\Python313\python.exe" script.py
```

En un entorno limpio es preferible agregar Python al PATH o usar un entorno virtual.

## 8. Labels con `\r`

OpenMV mostró:

```text
['aguacate\r', 'unknown\r']
```

Causa: line endings CRLF de Windows.

Mitigación:

```python
labels = [x.strip() for x in model.labels]
```

También puede guardarse el archivo `.txt` con LF.
