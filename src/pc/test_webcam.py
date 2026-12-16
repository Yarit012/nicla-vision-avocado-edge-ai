import cv2
import numpy as np
import tensorflow as tf

MODEL_PATH = "models/modelo_aguacate.keras"
CLASSES = ["AGUACATE", "UNKNOWN"]
IMG_SIZE = 96

model = tf.keras.models.load_model(MODEL_PATH, compile=False)
cam = cv2.VideoCapture(0)
if not cam.isOpened():
    raise RuntimeError("No se pudo abrir la camara")

print("Presiona Q para salir")
while True:
    ok, frame = cam.read()
    if not ok:
        break

    img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
    img = np.expand_dims(img, 0)

    pred = model.predict(img, verbose=0)[0]
    idx = int(np.argmax(pred))
    confidence = float(pred[idx])
    label = CLASSES[idx]

    if label == "AGUACATE" and confidence >= 0.80:
        text = f"AGUACATE {confidence * 100:.1f}%"
        color = (0, 255, 0)
    else:
        text = f"UNKNOWN {float(pred[1]) * 100:.1f}%"
        color = (0, 0, 255)

    cv2.putText(frame, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    cv2.imshow("Detector de Aguacate", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cam.release()
cv2.destroyAllWindows()
