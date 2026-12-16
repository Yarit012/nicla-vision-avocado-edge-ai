import csi
import time
import ml

cam = csi.CSI()
cam.reset()
cam.pixformat(csi.RGB565)
cam.framesize(csi.QVGA)
cam.snapshot(time=2000)

model = ml.Model("/flash/aguacate_ligero_openmv.tflite")
labels = [label.strip() for label in model.labels]

print("MODELO CARGADO")
print("Labels:", labels)
print("RAM:", model.ram)

clock = time.clock()
while True:
    clock.tick()
    img = cam.snapshot()
    output = model.predict([img])[0]
    scores = output.flatten().tolist()

    prob_aguacate = float(scores[0])
    prob_unknown = float(scores[1])

    if prob_aguacate >= 0.75:
        text = "AGUACATE %.1f%%" % (prob_aguacate * 100)
        color = (0, 255, 0)
    elif prob_unknown >= 0.75:
        text = "UNKNOWN %.1f%%" % (prob_unknown * 100)
        color = (255, 0, 0)
    else:
        text = "INCIERTO"
        color = (255, 255, 0)

    img.draw_string((5, 5), text, color=color, scale=2)
    print(
        "Aguacate: %.1f%%" % (prob_aguacate * 100),
        "| Unknown: %.1f%%" % (prob_unknown * 100),
        "| FPS: %.2f" % clock.fps(),
    )
