
import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import json
from pathlib import Path
from PIL import Image

# =====================================
# 1. PROJECT PATHS
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "traffic_sign_cnn_128_v2.keras"
CLASS_PATH = BASE_DIR / "models" / "class_names_cnn_128_v2.json"

IMAGE_SIZE = (128, 128)

# =====================================
# 2. PAGE SETTINGS
# =====================================

st.set_page_config(
    page_title="AI Traffic Sign Recognition",
    page_icon="🚦",
    layout="wide"
)

st.title("🚦 AI Traffic Sign Recognition")

st.write(
    "An AI-based system that recognizes Indian traffic signs "
    "and explains their meanings."
)

# =====================================
# 3. LOAD MODEL AND CLASS NAMES
# =====================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

@st.cache_data
def load_class_names():
    with open(CLASS_PATH, "r") as file:
        return json.load(file)

try:
    model = load_model()
    class_names = load_class_names()

except Exception as e:
    st.error(f"Could not load the model or class names: {e}")
    st.stop()


# =====================================
# 4. TRAFFIC SIGN MEANINGS
# =====================================

sign_meanings = {

    "ALL_MOTOR_VEHICLE_PROHIBITED":
        "All motor vehicles are prohibited from entering this road.",

    "AXLE_LOAD_LIMIT":
        "Vehicles exceeding the permitted weight on an axle must not proceed.",

    "BARRIER_AHEAD":
        "A barrier or gate is ahead. Slow down and be prepared to stop.",

    "BULLOCK_AND_HANDCART_PROHIBITED":
        "Bullock carts and handcarts are not permitted on this road.",

    "BULLOCK_PROHIBITED":
        "Bullocks and bullock-drawn traffic are prohibited in this area.",

    "CATTLE":
        "Cattle may cross or be present on the road. Drive carefully.",

    "COMPULSARY_AHEAD":
        "You must continue straight ahead.",

    "COMPULSARY_AHEAD_OR_TURN_LEFT":
        "You must either continue straight or turn left.",

    "COMPULSARY_AHEAD_OR_TURN_RIGHT":
        "You must either continue straight or turn right.",

    "COMPULSARY_CYCLE_TRACK":
        "Cyclists must use the designated cycle track.",

    "COMPULSARY_KEEP_LEFT":
        "Vehicles must keep to the left side of the road or obstruction.",

    "COMPULSARY_KEEP_RIGHT":
        "Vehicles must keep to the right side of the road or obstruction.",

    "COMPULSARY_MINIMUM_SPEED":
        "Vehicles must maintain at least the minimum speed displayed, where safe and permitted.",

    "COMPULSARY_SOUND_HORN":
        "Drivers are required to sound the horn as indicated by this sign.",

    "COMPULSARY_TURN_LEFT":
        "You must turn left.",

    "COMPULSARY_TURN_LEFT_AHEAD":
        "A compulsory left turn is required ahead.",

    "COMPULSARY_TURN_RIGHT":
        "You must turn right.",

    "COMPULSARY_TURN_RIGHT_AHEAD":
        "A compulsory right turn is required ahead.",

    "CROSS_ROAD":
        "A four-way road intersection is ahead. Reduce speed and watch for other traffic.",

    "CYCLE_CROSSING":
        "Cyclists may cross the road ahead. Watch for bicycles.",

    "CYCLE_PROHIBITED":
        "Cycles are not permitted on this road.",

    "DANGEROUS_DIP":
        "A sudden dip in the road is ahead. Slow down and proceed carefully.",

    "DIRECTION":
        "This sign provides directional information to help drivers follow the indicated route.",

    "FALLING_ROCKS":
        "There is a risk of falling rocks. Drive carefully and avoid stopping in the danger area.",

    "FERRY":
        "A ferry crossing is available ahead. Follow the directions and instructions provided.",

    "GAP_IN_MEDIAN":
        "There is an opening in the road median ahead. Watch for turning or crossing traffic.",

    "GIVE_WAY":
        "Give priority to traffic on the main road. Slow down and stop if necessary.",

    "GUARDED_LEVEL_CROSSING":
        "A railway level crossing with a gate or barrier is ahead. Follow the signals and barrier instructions.",

    "HANDCART_PROHIBITED":
        "Handcarts are not permitted on this road.",

    "HEIGHT_LIMIT":
        "Vehicles taller than the displayed height limit must not proceed.",

    "HORN_PROHIBITED":
        "Do not sound your vehicle's horn in this area.",

    "HUMP_OR_ROUGH_ROAD":
        "A speed breaker or uneven road surface is ahead. Reduce speed.",

    "LEFT_HAIR_PIN_BEND":
        "A sharp hairpin bend to the left is ahead. Slow down and turn carefully.",

    "LEFT_HAND_CURVE":
        "The road curves to the left ahead. Reduce speed and follow the curve.",

    "LEFT_REVERSE_BEND":
        "A series of reverse bends begins with a left turn. Drive carefully.",

    "LEFT_TURN_PROHIBITED":
        "Turning left is prohibited at this junction.",

    "LENGTH_LIMIT":
        "Vehicles longer than the displayed length limit must not proceed.",

    "LOAD_LIMIT":
        "Vehicles carrying a load exceeding the displayed weight limit must not proceed.",

    "LOOSE_GRAVEL":
        "Loose gravel is present on the road. Reduce speed and avoid sudden braking.",

    "MEN_AT_WORK":
        "Road work is taking place ahead. Slow down and watch for workers and equipment.",

    "NARROW_BRIDGE":
        "A narrow bridge is ahead. Slow down and cross carefully.",

    "NARROW_ROAD_AHEAD":
        "The road becomes narrower ahead. Reduce speed and proceed carefully.",

    "NO_ENTRY":
        "Vehicles are not allowed to enter this road.",

    "NO_PARKING":
        "Parking is prohibited in this area.",

    "NO_STOPPING_OR_STANDING":
        "Stopping or standing a vehicle is prohibited in this area, except where legally permitted.",

    "OVERTAKING_PROHIBITED":
        "Overtaking other vehicles is prohibited in this section of the road.",

    "PASS_EITHER_SIDE":
        "You may pass the obstruction from either the left or right side, as indicated by the sign.",

    "PEDESTRIAN_CROSSING":
        "A pedestrian crossing is ahead. Slow down and give pedestrians the right of way.",

    "PEDESTRIAN_PROHIBITED":
        "Pedestrians are not allowed in this area or on this road.",

    "PRIORITY_FOR_ONCOMING_VEHICLES":
        "Give priority to vehicles approaching from the opposite direction.",

    "QUAY_SIDE_OR_RIVER_BANK":
        "The road is close to a riverbank or waterfront. Be careful near the edge.",

    "RESTRICTION_ENDS":
        "The restriction indicated by the previous sign or signs has ended.",

    "RIGHT_HAIR_PIN_BEND":
        "A sharp hairpin bend to the right is ahead. Slow down and turn carefully.",

    "RIGHT_HAND_CURVE":
        "The road curves to the right ahead. Reduce speed and follow the curve.",

    "RIGHT_REVERSE_BEND":
        "A series of reverse bends begins with a right turn. Drive carefully.",

    "RIGHT_TURN_PROHIBITED":
        "Turning right is prohibited at this junction.",

    "ROAD_WIDENS_AHEAD":
        "The road becomes wider ahead. Watch for changes in traffic movement.",

    "ROUNDABOUT":
        "A roundabout is ahead. Slow down and give priority according to the road markings and signs.",

    "SCHOOL_AHEAD":
        "A school is nearby. Watch for children and reduce speed.",

    "SIDE_ROAD_LEFT":
        "A side road joins from the left. Watch for vehicles entering the road.",

    "SIDE_ROAD_RIGHT":
        "A side road joins from the right. Watch for vehicles entering the road.",

    "SLIPPERY_ROAD":
        "The road may be slippery. Avoid sudden braking or sharp turns.",

    "SPEED_LIMIT_15":
        "The maximum permitted speed is 15 km/h.",

    "SPEED_LIMIT_20":
        "The maximum permitted speed is 20 km/h.",

    "SPEED_LIMIT_30":
        "The maximum permitted speed is 30 km/h.",

    "SPEED_LIMIT_40":
        "The maximum permitted speed is 40 km/h.",

    "SPEED_LIMIT_5":
        "The maximum permitted speed is 5 km/h.",

    "SPEED_LIMIT_50":
        "The maximum permitted speed is 50 km/h.",

    "SPEED_LIMIT_60":
        "The maximum permitted speed is 60 km/h.",

    "SPEED_LIMIT_70":
        "The maximum permitted speed is 70 km/h.",

    "SPEED_LIMIT_80":
        "The maximum permitted speed is 80 km/h.",

    "STAGGERED_INTERSECTION":
        "A staggered road intersection is ahead. Watch for traffic joining from both sides.",

    "STEEP_ASCENT":
        "A steep uphill section is ahead. Use an appropriate gear and proceed carefully.",

    "STEEP_DESCENT":
        "A steep downhill section is ahead. Control your speed and avoid sudden braking.",

    "STOP":
        "Bring your vehicle to a complete stop. Proceed only when it is safe and permitted.",

    "STRAIGHT_PROHIBITED":
        "Driving straight ahead is prohibited. Follow the permitted direction shown by the signs.",

    "TONGA_PROHIBITED":
        "Tongas or horse-drawn carts are prohibited on this road.",

    "TRAFFIC_SIGNAL":
        "Traffic signals are ahead. Follow the red, amber and green signal indications.",

    "TRUCK_PROHIBITED":
        "Trucks are not permitted on this road.",

    "TURN_RIGHT":
        "The indicated direction is to turn right. Follow the road markings and other traffic signs.",

    "T_INTERSECTION":
        "A T-shaped road junction is ahead. Slow down and watch for traffic from both directions.",

    "UNGUARDED_LEVEL_CROSSING":
        "An unguarded railway crossing is ahead. Slow down, look both ways and cross only when safe.",

    "U_TURN_PROHIBITED":
        "Making a U-turn is prohibited at this location.",

    "WIDTH_LIMIT":
        "Vehicles wider than the displayed width limit must not proceed.",

    "Y_INTERSECTION":
        "A Y-shaped road junction is ahead. Choose the correct direction and proceed carefully."
}


# =====================================
# 5. IMAGE PREPROCESSING
# =====================================

def preprocess_image(image):

    image = image.convert("RGB")
    image = image.resize(IMAGE_SIZE)

    image_array = np.array(
        image,
        dtype=np.float32
    )

    # The model contains its own Rescaling layer.
    # Therefore, do not divide the image by 255 here.

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# =====================================
# 6. PREDICTION
# =====================================

def predict_image(image_array):

    predictions = model.predict(
        image_array,
        verbose=0
    )

    predicted_index = int(
        np.argmax(predictions[0])
    )

    confidence = float(
        predictions[0][predicted_index]
    )

    predicted_class = class_names[predicted_index]

    return predicted_class, confidence, predicted_index


# =====================================
# 7. GRAD-CAM
# =====================================

def generate_gradcam(image_array, class_index):

    target_layer = model.get_layer("activation_7")

    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[
            target_layer.output,
            model.output
        ]
    )

    with tf.GradientTape() as tape:

        conv_outputs, predictions = grad_model(
            image_array,
            training=False
        )

        loss = predictions[:, class_index]

    gradients = tape.gradient(
        loss,
        conv_outputs
    )

    if gradients is None:
        raise ValueError(
            "Could not calculate Grad-CAM gradients."
        )

    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(
        conv_outputs * pooled_gradients,
        axis=-1
    )

    heatmap = tf.maximum(
        heatmap,
        0
    )

    heatmap = heatmap / (
        tf.reduce_max(heatmap)
        + tf.keras.backend.epsilon()
    )

    return heatmap.numpy()


# =====================================
# 8. CREATE GRAD-CAM IMAGES
# =====================================

def create_gradcam_images(image, heatmap):

    original_image = np.array(
        image.convert("RGB").resize(IMAGE_SIZE)
    )

    heatmap = cv2.resize(
        heatmap,
        IMAGE_SIZE
    )

    heatmap = np.uint8(
        255 * heatmap
    )

    colored_heatmap = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )

    colored_heatmap = cv2.cvtColor(
        colored_heatmap,
        cv2.COLOR_BGR2RGB
    )

    overlay = cv2.addWeighted(
        original_image,
        0.6,
        colored_heatmap,
        0.4,
        0
    )

    return original_image, colored_heatmap, overlay


# =====================================
# 9. IMAGE UPLOAD
# =====================================

st.subheader("📷 Upload a Traffic Sign Image")

uploaded_file = st.file_uploader(
    "Choose a traffic sign image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    image_array = preprocess_image(image)

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.image(
            image,
            caption="Uploaded Traffic Sign",
            use_container_width=True
        )

    with st.spinner("Recognizing traffic sign..."):

        predicted_class, confidence, class_index = predict_image(
            image_array
        )

    # =================================
    # 10. RECOGNITION RESULT
    # =================================

    with col2:

        st.subheader("Recognition Result")

        readable_name = predicted_class.replace(
            "_", " "
        ).title()

        st.success(
            f"Predicted Sign: {readable_name}"
        )

        st.metric(
            "Model Confidence",
            f"{confidence * 100:.2f}%"
        )

        meaning = sign_meanings.get(
            predicted_class,
            "Meaning has not yet been added to the dictionary."
        )

        st.write("### Meaning")

        st.write(meaning)

        st.caption(
            "Confidence is the model's prediction score, "
            "not a guarantee that the classification is correct."
        )

    # =================================
    # 11. GRAD-CAM VISUALIZATION
    # =================================

    st.divider()

    st.subheader("🔍 Grad-CAM Visualization")

    try:

        heatmap = generate_gradcam(
            image_array,
            class_index
        )

        original, colored_heatmap, overlay = create_gradcam_images(
            image,
            heatmap
        )

        cam1, cam2, cam3 = st.columns(3)

        with cam1:

            st.image(
                original,
                caption="Original Image",
                use_container_width=True
            )

        with cam2:

            st.image(
                colored_heatmap,
                caption="Grad-CAM Heatmap",
                use_container_width=True
            )

        with cam3:

            st.image(
                overlay,
                caption="Grad-CAM Overlay",
                use_container_width=True
            )

        st.info(
            "Grad-CAM highlights image regions that influenced "
            "the model's prediction. It is an explanation aid "
            "and does not guarantee prediction correctness."
        )

    except Exception as e:

        st.warning(
            f"Grad-CAM could not be generated: {e}"
        )


# =====================================
# 12. ABOUT THE PROJECT
# =====================================

st.divider()

st.subheader("ℹ️ About the Project")

st.write("""
This project uses a Convolutional Neural Network (CNN) with
residual connections to classify Indian traffic sign images
into 85 categories.
""")

st.write("### The system provides:")

st.markdown("""
- Traffic sign classification
- Prediction confidence
- Meanings of all 85 traffic sign categories
- Basic road safety guidance
- Grad-CAM visualization
""")

st.write("""
The model is an image classifier. It does not independently
detect or locate multiple traffic signs in a full road scene.
""")

st.info(
    "Always follow actual road signs and traffic rules. "
    "This project is an educational prototype, not a replacement "
    "for a certified road safety system."
)
