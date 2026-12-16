from pathlib import Path
import random

import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parents[2]
DATASET_DIR = BASE_DIR / "local_dataset"
MODEL_PATH = BASE_DIR / "models" / "aguacate_ligero.keras"
OUTPUT_PATH = BASE_DIR / "models" / "aguacate_ligero_openmv.tflite"
LABELS_PATH = BASE_DIR / "models" / "aguacate_ligero_openmv.txt"
IMG_SIZE = 64
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".jfif"}

model = tf.keras.models.load_model(MODEL_PATH, compile=False)

images = []
for folder in [DATASET_DIR / "aguacate.class", DATASET_DIR / "unknown.class"]:
    images += [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTS]

random.seed(123)
random.shuffle(images)
images = images[:100]


def load_image(path):
    img = tf.io.read_file(str(path))
    img = tf.io.decode_image(img, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
    img = tf.cast(img, tf.float32)
    return tf.expand_dims(img, 0)


def representative_dataset():
    for path in images:
        yield [load_image(path)]


converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_dataset
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8

# Compatibility workaround used in the functional project build.
# This is an experimental/private TensorFlow flag and should be retested
# whenever TensorFlow/OpenMV versions change.
converter._experimental_disable_per_channel_quantization_for_dense_layers = True

tflite = converter.convert()
OUTPUT_PATH.write_bytes(tflite)
LABELS_PATH.write_text("aguacate\nunknown\n", encoding="utf-8", newline="\n")

interpreter = tf.lite.Interpreter(model_path=str(OUTPUT_PATH))
interpreter.allocate_tensors()
print("Input:", interpreter.get_input_details()[0])
print("Output:", interpreter.get_output_details()[0])
print(f"Size: {OUTPUT_PATH.stat().st_size / 1024:.2f} KB")
