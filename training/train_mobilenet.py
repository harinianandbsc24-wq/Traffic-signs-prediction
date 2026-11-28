
import tensorflow as tf
import numpy as np
import json
from pathlib import Path
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)

# -----------------------------------
# 1. Project paths and settings
# -----------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = (
    BASE_DIR / "dataset" /
    "Indian-Traffic-Sign-Classification" / "Dataset"
)

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
SEED = 123

print("Starting MobileNetV2 training...")

# -----------------------------------
# 2. Load training and validation data
# -----------------------------------

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR / "train",
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int"
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR / "train",
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

class_names = train_ds.class_names
num_classes = len(class_names)

print("Number of classes:", num_classes)

# Save class names
with open(MODEL_DIR / "class_names_mobilenet.json", "w") as f:
    json.dump(class_names, f, indent=4)

# -----------------------------------
# 3. Calculate class weights
# -----------------------------------

valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

class_counts = []

for class_name in class_names:
    folder = DATASET_DIR / "train" / class_name

    count = sum(
        1 for file in folder.iterdir()
        if file.suffix.lower() in valid_extensions
    )

    class_counts.append(count)

total_images = sum(class_counts)

class_weights = {}

for i, count in enumerate(class_counts):
    weight = total_images / (
        num_classes * max(count, 1)
    )
    class_weights[i] = min(weight, 5.0)

print("Class weights calculated!")

# -----------------------------------
# 4. Data augmentation
# -----------------------------------

augmentation = tf.keras.Sequential([
    layers.RandomRotation(0.04),
    layers.RandomTranslation(0.05, 0.05),
    layers.RandomZoom(0.08),
    layers.RandomContrast(0.10)
])

# -----------------------------------
# 5. Load MobileNetV2
# -----------------------------------

base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

# Initially freeze pretrained layers
base_model.trainable = False

# -----------------------------------
# 6. Build classification model
# -----------------------------------

inputs = layers.Input(shape=(224, 224, 3))

x = augmentation(inputs)

# MobileNetV2 preprocessing
x = layers.Rescaling(
    scale=1.0 / 127.5,
    offset=-1
)(x)

x = base_model(x, training=False)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dense(256, activation="relu")(x)

x = layers.Dropout(0.4)(x)

outputs = layers.Dense(
    num_classes,
    activation="softmax"
)(x)

model = models.Model(inputs, outputs)

# -----------------------------------
# 7. Compile model
# -----------------------------------

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0005
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# -----------------------------------
# 8. Training callbacks
# -----------------------------------

model_path = MODEL_DIR / "traffic_sign_mobilenet.keras"

callbacks = [
    ModelCheckpoint(
        str(model_path),
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=0.000001,
        verbose=1
    )
]

# -----------------------------------
# 9. Prepare datasets
# -----------------------------------

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)

# -----------------------------------
# 10. Initial training
# -----------------------------------

print("\nStarting initial training...")

history1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=12,
    class_weight=class_weights,
    callbacks=callbacks
)

# -----------------------------------
# 11. Fine-tuning
# -----------------------------------

print("\nStarting fine-tuning...")

base_model.trainable = True

# Freeze most layers and fine-tune only the last 30
for layer in base_model.layers[:-30]:
    layer.trainable = False

# Keep Batch Normalization layers frozen
for layer in base_model.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.00001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

history2 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10,
    class_weight=class_weights,
    callbacks=callbacks
)

# -----------------------------------
# 12. Save best model
# -----------------------------------

best_model = tf.keras.models.load_model(model_path)

print("\nMobileNetV2 training completed!")

print("Best validation accuracy:",
      round(max(
          history1.history["val_accuracy"] +
          history2.history["val_accuracy"]
      ) * 100, 2), "%")

print("Model saved:", model_path)
print("Class names saved:", MODEL_DIR / "class_names_mobilenet.json")