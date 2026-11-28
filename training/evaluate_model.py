
import tensorflow as tf
import os

# Step 1: Load the trained model
model = tf.keras.models.load_model(
    "models/traffic_sign_cnn.keras"
)

# Step 2: Dataset location
DATASET_DIR = r"C:\Users\Harini A\Desktop\AI-Traffic-Sign-Recognition\dataset\Indian-Traffic-Sign-Classification\Dataset"

# Step 3: Load class names
import json

with open("models/class_names.json", "r") as file:
    class_names = json.load(file)

# Step 4: Load test dataset
test_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATASET_DIR, "test"),
    class_names=class_names,
    image_size=(64, 64),
    batch_size=32
)

# Step 5: Normalize test images
normalization_layer = tf.keras.layers.Rescaling(1./255)

test_ds = test_ds.map(
    lambda x, y: (normalization_layer(x), y)
)

# Step 6: Evaluate model
test_loss, test_accuracy = model.evaluate(test_ds)

print("\nMODEL EVALUATION RESULTS")
print("Test Loss:", test_loss)
print("Test Accuracy:", round(test_accuracy * 100, 2), "%")
