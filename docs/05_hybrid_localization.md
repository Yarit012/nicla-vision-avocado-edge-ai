# 05 — Localización híbrida con bounding box

## Motivación

El clasificador binario responde:

```text
¿hay un aguacate en la imagen?
```

pero no responde:

```text
¿dónde está el aguacate?
```

Una red de clasificación no produce coordenadas `(x, y, w, h)`.

Para obtener un cuadro visual antes de entrenar un detector real, se construyó un pipeline híbrido:

1. segmentación LAB por color;
2. `find_blobs()` para encontrar regiones candidatas;
3. selección del blob más grande;
4. clasificación CNN de la imagen;
5. si la CNN confirma aguacate, se dibuja el rectángulo del blob.

## Error corregido de API

La primera implementación usaba:

```python
blob.area()
blob.rect()
```

En OpenMV v5 los valores observados son atributos del `Blob`/attrtuple, por lo que la versión correcta fue:

```python
blob.area
blob.rect
```

El error producido era:

```text
TypeError: 'tuple' object isn't callable
```

Después de corregirlo, la localización híbrida funcionó.

## Limitaciones

La caja no proviene de la CNN. Por eso puede fallar con:

- otros objetos verdes;
- cambios de iluminación;
- aguacates muy oscuros o muy claros;
- fondos con colores similares.

La CNN reduce falsos positivos, pero la geometría del cuadro sigue dependiendo de visión clásica.

## Código

Ver:

[`src/openmv/hybrid_bbox.py`](../src/openmv/hybrid_bbox.py)

## Por qué se mantiene en el repositorio

Aunque FOMO es la solución futura, este enfoque es útil como baseline porque:

- es interpretable;
- consume pocos recursos;
- sirve para comparar latencia y robustez;
- muestra claramente la diferencia entre clasificación y object detection.
