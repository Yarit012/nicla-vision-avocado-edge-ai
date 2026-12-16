# EXPERIMENTAL / NOT YET VALIDATED IN THIS PROJECT.
# Use after exporting an OpenMV Library from a trained Edge Impulse FOMO model.

import csi
import ml
from ml.postprocessing.edgeimpulse import Fomo

cam = csi.CSI()
cam.reset()
cam.pixformat(csi.RGB565)
cam.framesize(csi.QVGA)
cam.snapshot(time=2000)

model = ml.Model(
    "/flash/trained.tflite",
    postprocess=Fomo(threshold=0.4),
)
labels = [x.strip() for x in model.labels] if model.labels else []

while True:
    img = cam.snapshot()
    detections_per_class = model.predict([img])

    for class_index, detections in enumerate(detections_per_class):
        label = labels[class_index] if class_index < len(labels) else str(class_index)
        for rect, score in detections:
            img.draw_rectangle(rect, color=(0, 255, 0), thickness=2)
            x, y, _, _ = rect
            img.draw_string(
                (x, max(0, y - 12)),
                "%s %.0f%%" % (label.upper(), score * 100),
                color=(0, 255, 0),
            )
