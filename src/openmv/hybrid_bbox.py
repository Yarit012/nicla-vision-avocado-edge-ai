import csi
import time
import ml

cam = csi.CSI()
cam.reset()
cam.pixformat(csi.RGB565)
cam.framesize(csi.QVGA)
cam.snapshot(time=2000)

model = ml.Model("/flash/aguacate_ligero_openmv.tflite")
clock = time.clock()

# Calibrar con OpenMV Threshold Editor para el entorno real.
AGUACATE_COLOR = (15, 60, -35, 5, 0, 45)

while True:
    clock.tick()
    img = cam.snapshot()

    blobs = img.find_blobs(
        [AGUACATE_COLOR],
        pixels_threshold=200,
        area_threshold=200,
        merge=True,
    )

    best = None
    for blob in blobs:
        # En OpenMV v5 estos son atributos, no funciones.
        if best is None or blob.area > best.area:
            best = blob

    if best is not None:
        rect = best.rect
        result = model.predict([img])[0]
        scores = result.flatten().tolist()
        prob_aguacate = float(scores[0])

        if prob_aguacate >= 0.70:
            img.draw_rectangle(rect, color=(0, 255, 0), thickness=3)
            x, y, _, _ = rect
            text_y = y - 15 if y >= 15 else y
            img.draw_string(
                (x, text_y),
                "AGUACATE %.0f%%" % (prob_aguacate * 100),
                color=(0, 255, 0),
            )
            print("AGUACATE %.1f%%" % (prob_aguacate * 100), "RECT:", rect)

    print("FPS: %.2f" % clock.fps())
