from pathlib import Path
import random

import numpy as np
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parents[2]
DATASET_DIR = BASE_DIR / "local_dataset"
AGUACATE_DIR = DATASET_DIR / "aguacate.class"
UNKNOWN_DIR = DATASET_DIR / "unknown.class"

IMG_SIZE = 96
BATCH_SIZE = 16
EPOCHS = 30
SEED = 123
VAL_SPLIT = 0.20
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".jfif"}

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


def image_files(folder):
    return [str(p) for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTS]


def split(items):
    random.shuffle(items)
    n_val = max(1, int(len(items) * VAL_SPLIT))
    return items[n_val:], items[:n_val]


def load_image(path, label):
    img = tf.io.read_file(path)
    img = tf.io.decode_image(img, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
    return tf.cast(img, tf.float32), label


aguacates = image_files(AGUACATE_DIR)
unknowns = image_files(UNKNOWN_DIR)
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
    tf.keras.layers.RandomRotation(0.12),
    tf.keras.layers.RandomZoom(0.15),
    tf.keras.layers.RandomContrast(0.15),
])

base = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights="imagenet",
    alpha=0.35,
)
base.trainable = False

inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = augmentation(inputs)
x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
x = base(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.20)(x)
outputs = tf.keras.layers.Dense(2, activation="softmax")(x)
model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5),
]

model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks)
loss, acc = model.evaluate(val_ds, verbose=0)
print(f"Validation loss: {loss:.4f}")
print(f"Validation accuracy: {acc * 100:.2f}%")

real, pred = [], []
for imgs, labels in val_ds:
    p = np.argmax(model.predict(imgs, verbose=0), axis=1)
    real.extend(labels.numpy())
    pred.extend(p)
print(tf.math.confusion_matrix(real, pred, num_classes=2).numpy())

model.save(BASE_DIR / "models" / "modelo_aguacate.keras")
