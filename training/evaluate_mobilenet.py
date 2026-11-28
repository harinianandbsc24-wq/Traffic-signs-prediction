
import tensorflow as tf
import numpy as np
import json
from pathlib import Path
from sklearn.metrics import (
    classification_report,
    confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

TEST_DIR = (
    BASE_DIR / "dataset" /
    "Indian-Traffic-Sign-Classification" / "Dataset" / "test"
)

MODEL_PATH = BASE_DIR / "models" / "traffic_sign_mobilenet.keras"

CLASS_PATH = BASE_DIR / "models" / "class_names_mobilenet.json"

# Load model
print("Loading MobileNetV2 model...")
model = tf.keras.models.load_model(MODEL_PATH)

# Load class names
with open(CLASS_PATH, "r") as f:
    class_names = json.load(f)

# Load test dataset
test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=(224, 224),
    batch_size=16,
    shuffle=False,
    label_mode="int"
)

print("\nEvaluating test dataset...")

# Evaluate model
loss, accuracy = model.evaluate(test_ds)

print("\nTEST RESULTS")
print("--------------------------")
print("Test Loss:", round(loss, 4))
print("Test Accuracy:", round(accuracy * 100, 2), "%")

# Get predictions and actual labels
y_true = np.concatenate([
    labels.numpy() for images, labels in test_ds
])

predictions = model.predict(test_ds)
y_pred = np.argmax(predictions, axis=1)

# Classification report
print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_true,
    y_pred,
    labels=list(range(len(class_names))),
    target_names=class_names,
    zero_division=0
))

# Confusion matrix
cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(len(class_names)))
)

plt.figure(figsize=(22, 18))
sns.heatmap(
    cm,
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("MobileNetV2 Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.xticks(rotation=90, fontsize=6)
plt.yticks(fontsize=6)
plt.tight_layout()

# Save confusion matrix
results_dir = BASE_DIR / "results"
results_dir.mkdir(exist_ok=True)

plt.savefig(
    results_dir / "mobilenet_confusion_matrix.png",
    dpi=200
)

plt.show()

print("\nEvaluation completed!")
