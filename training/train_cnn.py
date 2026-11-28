
import tensorflow as tf
import numpy as np
import json
from pathlib import Path

# =====================================
# 1. PROJECT PATHS
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = (
    BASE_DIR / "dataset" /
    "Indian-Traffic-Sign-Classification" / "Dataset"
)

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 60

tf.keras.utils.set_random_seed(123)

print("Starting improved CNN V2 training...")


# =====================================
# 2. LOAD TRAINING DATA
# =====================================

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR / "train",
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

class_names = train_ds.class_names
num_classes = len(class_names)

print("Number of classes:", num_classes)


# =====================================
# 3. LOAD VALIDATION DATA
# =====================================

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR / "train",
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# =====================================
# 4. CALCULATE CLASS WEIGHTS
# =====================================

extensions = {".jpg", ".jpeg", ".png", ".bmp"}

class_counts = []

for name in class_names:

    folder = DATASET_DIR / "train" / name

    count = sum(
        1 for file in folder.iterdir()
        if file.suffix.lower() in extensions
    )

    class_counts.append(count)

total_images = sum(class_counts)

class_weights = {}

for i, count in enumerate(class_counts):

    weight = np.sqrt(
        total_images / (num_classes * max(count, 1))
    )

    class_weights[i] = min(float(weight), 3.0)

print("Balanced class weights calculated!")


# =====================================
# 5. DATA AUGMENTATION
# =====================================

data_augmentation = tf.keras.Sequential([

    tf.keras.layers.RandomRotation(0.03),

    tf.keras.layers.RandomTranslation(
        0.05, 0.05
    ),

    tf.keras.layers.RandomZoom(0.08),

    tf.keras.layers.RandomContrast(0.10)

], name="data_augmentation")


# =====================================
# 6. RESIDUAL CNN BLOCK
# =====================================

def residual_block(x, filters):

    shortcut = x

    # First convolution
    x = tf.keras.layers.Conv2D(
        filters,
        3,
        padding="same",
        use_bias=False
    )(x)

    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)

    # Second convolution
    x = tf.keras.layers.Conv2D(
        filters,
        3,
        padding="same",
        use_bias=False
    )(x)

    x = tf.keras.layers.BatchNormalization()(x)

    # Match shortcut dimensions
    if shortcut.shape[-1] != filters:

        shortcut = tf.keras.layers.Conv2D(
            filters,
            1,
            padding="same",
            use_bias=False
        )(shortcut)

        shortcut = tf.keras.layers.BatchNormalization()(shortcut)

    # Residual connection
    x = tf.keras.layers.Add()([x, shortcut])

    x = tf.keras.layers.Activation("relu")(x)

    x = tf.keras.layers.MaxPooling2D()(x)

    return x


# =====================================
# 7. BUILD CNN MODEL
# =====================================

inputs = tf.keras.Input(
    shape=(128, 128, 3)
)

x = data_augmentation(inputs)

x = tf.keras.layers.Rescaling(
    1.0 / 255
)(x)

# CNN blocks
x = residual_block(x, 32)

x = residual_block(x, 64)

x = residual_block(x, 128)

x = residual_block(x, 256)

# Classification layers
x = tf.keras.layers.GlobalAveragePooling2D()(x)

x = tf.keras.layers.Dense(
    256,
    activation="relu"
)(x)

x = tf.keras.layers.Dropout(0.30)(x)

outputs = tf.keras.layers.Dense(
    num_classes,
    activation="softmax"
)(x)

model = tf.keras.Model(inputs, outputs)

model.summary()


# =====================================
# 8. COMPILE MODEL
# =====================================

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0003
    ),

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]
)


# =====================================
# 9. CALLBACKS
# =====================================

early_stopping = tf.keras.callbacks.EarlyStopping(

    monitor="val_accuracy",

    patience=12,

    mode="max",

    restore_best_weights=True,

    verbose=1
)

reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(

    monitor="val_loss",

    factor=0.5,

    patience=4,

    min_lr=0.000005,

    verbose=1
)

checkpoint = tf.keras.callbacks.ModelCheckpoint(

    MODEL_DIR / "traffic_sign_cnn_128_v2.keras",

    monitor="val_accuracy",

    mode="max",

    save_best_only=True,

    verbose=1
)


# =====================================
# 10. PREFETCH DATA
# =====================================

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(AUTOTUNE)

val_ds = val_ds.prefetch(AUTOTUNE)


# =====================================
# 11. TRAIN MODEL
# =====================================

history = model.fit(

    train_ds,

    validation_data=val_ds,

    epochs=EPOCHS,

    class_weight=class_weights,

    callbacks=[
        early_stopping,
        reduce_lr,
        checkpoint
    ]
)


# =====================================
# 12. SAVE CLASS NAMES
# =====================================

with open(
    MODEL_DIR / "class_names_cnn_128_v2.json",
    "w"
) as file:

    json.dump(class_names, file, indent=4)


# =====================================
# 13. DISPLAY RESULTS
# =====================================

best_epoch = np.argmax(
    history.history["val_accuracy"]
)

best_train_accuracy = (
    history.history["accuracy"][best_epoch] * 100
)

best_val_accuracy = (
    history.history["val_accuracy"][best_epoch] * 100
)

print("\n====================================")
print("CNN V2 TRAINING COMPLETED!")
print("====================================")

print(
    "Best training accuracy:",
    round(best_train_accuracy, 2), "%"
)

print(
    "Best validation accuracy:",
    round(best_val_accuracy, 2), "%"
)

print(
    "Model saved:",
    MODEL_DIR / "traffic_sign_cnn_128_v2.keras"
)

print("Class names saved successfully!")
