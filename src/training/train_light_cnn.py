from pathlib import Path
import random

import numpy as np
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parents[2]
DATASET_DIR = BASE_DIR / "local_dataset"
AGUACATE_DIR = DATASET_DIR / "aguacate.class"
UNKNOWN_DIR = DATASET_DIR / "unknown.class"

IMG_SIZE = 64
BATCH_SIZE = 16
EPOCHS = 40
SEED = 123
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".jfif"}

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


def get_images(folder):
    return [str(p) for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTS]


def split(items):
    random.shuffle(items)
    n_val = max(1, int(len(items) * 0.20))
    return items[n_val:], items[:n_val]


def load_image(path, label):
    img = tf.io.read_file(path)
    img = tf.io.decode_image(img, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
    return tf.cast(img, tf.float32), label


aguacates = get_images(AGUACATE_DIR)
unknowns = get_images(UNKNOWN_DIR)
train_a, val_a = split(aguacates)
train_u, val_u = split(unknowns)

train_paths = train_a + train_u
train_labels = [0] * len(train_a) + [1] * len(train_u)
val_paths = val_a + val_u
val_labels = [0] * len(val_a) + [1] * len(val_u)

train_ds = tf.data.Dataset.from_tensor_slices((train_paths, train_labels))
train_ds = train_ds.shuffle(len(train_paths), seed=SEED).map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
train_ds = train_ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

val_ds = tf.data.Dataset.from_tensor_slices((val_paths, val_labels))
val_ds = val_ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.10),
    tf.keras.layers.RandomZoom(0.10),
    tf.keras.layers.RandomContrast(0.10),
])


def augment(img, label):
    return augmentation(img, training=True), label


train_aug = train_ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)

model = tf.keras.Sequential([
    tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
    tf.keras.layers.Rescaling(1.0 / 255.0),
    tf.keras.layers.Conv2D(8, 3, strides=2, padding="same", activation="relu"),
    tf.keras.layers.Conv2D(16, 3, strides=2, padding="same", activation="relu"),
    tf.keras.layers.Conv2D(24, 3, strides=2, padding="same", activation="relu"),
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(2, activation="softmax"),
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=7, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=3, factor=0.5, min_lr=1e-5),
]

model.fit(train_aug, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks)
loss, acc = model.evaluate(val_ds, verbose=0)
print(f"Accuracy final: {acc * 100:.2f}%")

real, pred = [], []
for imgs, labels in val_ds:
    y = np.argmax(model.predict(imgs, verbose=0), axis=1)
    real.extend(labels.numpy())
    pred.extend(y)
print("Matriz de confusion:")
print(tf.math.confusion_matrix(real, pred, num_classes=2).numpy())

keras_path = BASE_DIR / "models" / "aguacate_ligero.keras"
model.save(keras_path)


def representative_dataset():
    count = 0
    for images, _ in train_ds:
        for image in images:
            yield [tf.expand_dims(tf.cast(image, tf.float32), 0)]
            count += 1
            if count >= 100:
                return


converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_dataset
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8

tflite = converter.convert()
tflite_path = BASE_DIR / "models" / "aguacate_ligero_int8.tflite"
tflite_path.write_bytes(tflite)
(BASE_DIR / "models" / "aguacate_ligero_int8.txt").write_text("aguacate\nunknown\n", encoding="utf-8")
print(f"Tamaño TFLite: {tflite_path.stat().st_size / 1024:.2f} KB")
