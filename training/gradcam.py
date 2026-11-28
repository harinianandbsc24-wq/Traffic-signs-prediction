
import tensorflow as tf
import numpy as np
import cv2
import json
import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image, ImageOps


# ========================================
# 1. PROJECT PATHS
# ========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "traffic_sign_cnn_128_v2.keras"
CLASS_PATH = BASE_DIR / "models" / "class_names_cnn_128_v2.json"
RESULTS_DIR = BASE_DIR / "results"

IMAGE_SIZE = 128


# ========================================
# 2. LOAD MODEL AND CLASS NAMES
# ========================================

print("\nLoading CNN model...")

model = tf.keras.models.load_model(MODEL_PATH)

# Build model
model(tf.zeros((1, IMAGE_SIZE, IMAGE_SIZE, 3)), training=False)

with open(CLASS_PATH, "r") as file:
    class_names = json.load(file)

print("CNN model loaded successfully!")


# ========================================
# 3. SELECT CONVOLUTIONAL LAYER
# ========================================

conv_layers = [
    layer for layer in model.layers
    if isinstance(layer, tf.keras.layers.Conv2D)
]

if len(conv_layers) < 2:
    raise ValueError("Not enough convolutional layers found.")

# Second-last convolutional layer
# provides a balance between feature detail
# and semantic information.

target_layer = conv_layers[-2]

print("Selected Grad-CAM layer:", target_layer.name)


# ========================================
# 4. BUILD GRAD-CAM MODEL
# ========================================

grad_model = tf.keras.Model(
    inputs=model.inputs,
    outputs=[
        target_layer.output,
        model.output
    ]
)

print("Grad-CAM model created successfully!")


# ========================================
# 5. ENTER IMAGE PATH
# ========================================

image_path = input(
    "\nEnter traffic sign image path: "
).strip().strip('"')

image_file = Path(image_path)

if not image_file.is_file():
    raise FileNotFoundError(
        f"Image not found: {image_path}"
    )


# ========================================
# 6. LOAD ORIGINAL IMAGE
# ========================================

original_img = Image.open(image_file)

original_img = ImageOps.exif_transpose(
    original_img
).convert("RGB")

original_image = np.array(original_img)

height, width = original_image.shape[:2]

print("Original image size:", width, "x", height)


# ========================================
# 7. PREPARE CNN INPUT
# ========================================

resized_img = original_img.resize(
    (IMAGE_SIZE, IMAGE_SIZE),
    Image.Resampling.LANCZOS
)

img_array = np.array(
    resized_img
).astype("float32")

# Check whether the model already contains
# a Rescaling layer.

has_rescaling = any(
    isinstance(layer, tf.keras.layers.Rescaling)
    for layer in model.layers
)

# Avoid applying normalization twice.

if not has_rescaling:
    img_array = img_array / 255.0

img_array = np.expand_dims(
    img_array,
    axis=0
)

input_tensor = tf.convert_to_tensor(img_array)


# ========================================
# 8. GENERATE GRAD-CAM
# ========================================

with tf.GradientTape() as tape:

    conv_features, predictions = grad_model(
        input_tensor,
        training=False
    )

    predicted_class = tf.argmax(
        predictions[0],
        output_type=tf.int32
    )

    class_score = predictions[0, predicted_class]

gradients = tape.gradient(
    class_score,
    conv_features
)

if gradients is None:
    raise ValueError(
        "Grad-CAM gradients could not be calculated."
    )

print("Gradients calculated successfully!")


# ========================================
# 9. CALCULATE HEATMAP
# ========================================

pooled_gradients = tf.reduce_mean(
    gradients,
    axis=(0, 1, 2)
)

conv_features = conv_features[0]

heatmap = tf.reduce_sum(
    conv_features * pooled_gradients,
    axis=-1
)

heatmap = tf.maximum(
    heatmap,
    0
)

heatmap = heatmap.numpy()

heatmap = heatmap / (
    np.max(heatmap) + 1e-8
)


# ========================================
# 10. RESIZE AND SMOOTH HEATMAP
# ========================================

heatmap_resized = cv2.resize(
    heatmap,
    (width, height),
    interpolation=cv2.INTER_CUBIC
)

heatmap_resized = np.clip(
    heatmap_resized,
    0,
    1
)

# Apply light smoothing

sigma = max(
    0.5,
    min(height, width) / 500
)

heatmap_resized = cv2.GaussianBlur(
    heatmap_resized,
    (0, 0),
    sigmaX=sigma,
    sigmaY=sigma
)

heatmap_resized = heatmap_resized / (
    np.max(heatmap_resized) + 1e-8
)


# ========================================
# 11. CREATE COLOURED HEATMAP
# ========================================

heatmap_uint8 = np.uint8(
    heatmap_resized * 255
)

heatmap_color = cv2.applyColorMap(
    heatmap_uint8,
    cv2.COLORMAP_TURBO
)

heatmap_color = cv2.cvtColor(
    heatmap_color,
    cv2.COLOR_BGR2RGB
)


# ========================================
# 12. CREATE HEATMAP OVERLAY
# ========================================

overlay = cv2.addWeighted(
    original_image,
    0.70,
    heatmap_color,
    0.30,
    0
)


# ========================================
# 13. GET PREDICTION
# ========================================

class_index = int(
    predicted_class.numpy()
)

predicted_name = class_names[class_index]

confidence = float(
    predictions[0, class_index].numpy()
) * 100

print("\n========== GRAD-CAM RESULTS ==========")

print("Predicted Sign:", predicted_name)

print("Confidence:", round(confidence, 2), "%")

print("Grad-CAM Layer:", target_layer.name)

print("======================================")


# ========================================
# 14. SAVE RESULTS
# ========================================

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

save_path = RESULTS_DIR / "gradcam_result.png"

fig, axes = plt.subplots(
    1, 3,
    figsize=(18, 7)
)

fig.suptitle(
    f"Prediction: {predicted_name} | "
    f"Confidence: {confidence:.2f}%",
    fontsize=17
)

axes[0].imshow(original_image)

axes[0].set_title("Original Traffic Sign")

axes[1].imshow(heatmap_color)

axes[1].set_title("Grad-CAM Heatmap")

axes[2].imshow(overlay)

axes[2].set_title("Grad-CAM Overlay")

for ax in axes:
    ax.axis("off")

plt.tight_layout()

plt.savefig(
    save_path,
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.show()

print("\nGrad-CAM completed successfully!")

print("Saved at:", save_path)
