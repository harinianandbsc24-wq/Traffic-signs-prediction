import streamlit as st
import tensorflow as tf
import numpy as np
import json
import sqlite3
import io
import cv2
import pandas as pd
import matplotlib.pyplot as plt
import time
import threading
import av
import streamlit.components.v1 as components

from pathlib import Path
from datetime import datetime
from PIL import Image
from streamlit_webrtc import webrtc_streamer, WebRtcMode
from streamlit_geolocation import streamlit_geolocation
from streamlit_autorefresh import st_autorefresh


# =====================================================
# 1. PROJECT SETTINGS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "traffic_sign_cnn_128_v2.keras"
CLASS_NAMES_PATH = BASE_DIR / "models" / "class_names_cnn_128_v2.json"
DATABASE_PATH = BASE_DIR / "traffic_sign_history.db"

IMAGE_SIZE = (128, 128)
GRAD_CAM_LAYER = "activation_7"
PREDICTION_BATCH_SIZE = 32
CONFIDENCE_THRESHOLD = 0.60


# =====================================================
# 2. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AI Traffic Sign Recognition",
    page_icon="🚦",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background-color: #f4f7fb;
}
[data-testid="stSidebar"] {
    background-color: #10243e;
}
[data-testid="stSidebar"] * {
    color: white;
}
.main-title {
    font-size: 34px;
    font-weight: 750;
    color: #10243e;
}
.subtitle {
    font-size: 16px;
    color: #64748b;
}
.info-card {
    background-color: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #e2e8f0;
    margin-bottom: 12px;
}
h1, h2, h3 {
    color: #10243e;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. DATABASE
# =====================================================

def create_database():

    connection = sqlite3.connect(DATABASE_PATH)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            upload_date TEXT,
            file_name TEXT,
            predicted_sign TEXT,
            confidence REAL,
            actual_sign TEXT,
            image BLOB
        )
    """)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS live_detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            detected_at TEXT NOT NULL,
            predicted_sign TEXT NOT NULL,
            confidence REAL NOT NULL,
            latitude REAL,
            longitude REAL,
            location_accuracy REAL
        )
    """)

    connection.commit()
    connection.close()


def save_prediction(file_name, predicted_sign, confidence, image_bytes):

    connection = sqlite3.connect(DATABASE_PATH)

    connection.execute("""
        INSERT INTO predictions
        (upload_date, file_name, predicted_sign,
         confidence, actual_sign, image)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        file_name,
        predicted_sign,
        float(confidence),
        None,
        image_bytes
    ))

    connection.commit()
    connection.close()


def get_history():

    connection = sqlite3.connect(DATABASE_PATH)

    df = pd.read_sql_query(
        "SELECT * FROM predictions ORDER BY id DESC",
        connection
    )

    connection.close()
    return df


def get_live_detections():

    connection = sqlite3.connect(DATABASE_PATH)

    df = pd.read_sql_query(
        "SELECT * FROM live_detections ORDER BY id DESC",
        connection
    )

    connection.close()
    return df


def save_live_detection(sign, confidence, latitude, longitude, accuracy):

    connection = sqlite3.connect(DATABASE_PATH)

    connection.execute("""
        INSERT INTO live_detections
        (detected_at, predicted_sign, confidence,
         latitude, longitude, location_accuracy)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        sign,
        float(confidence),
        latitude,
        longitude,
        accuracy
    ))

    connection.commit()
    connection.close()


def update_actual_label(record_id, actual_label):

    connection = sqlite3.connect(DATABASE_PATH)

    connection.execute("""
        UPDATE predictions
        SET actual_sign = ?
        WHERE id = ?
    """, (actual_label, record_id))

    connection.commit()
    connection.close()


create_database()


# =====================================================
# 4. LOAD MODEL AND CLASS NAMES
# =====================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_data
def load_class_names():

    if not CLASS_NAMES_PATH.exists():
        raise FileNotFoundError(
            f"Class names file not found: {CLASS_NAMES_PATH}"
        )

    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, dict):

        try:
            names = [data[str(i)] for i in range(len(data))]
        except KeyError:
            names = list(data.values())

    elif isinstance(data, list):
        names = data

    else:
        raise ValueError("Unsupported class names JSON format.")

    return names


try:

    model = load_model()
    class_names = load_class_names()

    if model.output_shape[-1] != len(class_names):
        raise ValueError(
            "The number of model output classes does not match "
            "the number of class names in the JSON file."
        )

except Exception as error:

    st.error(f"Unable to load the model: {error}")
    st.stop()


# =====================================================
# 5. TRAFFIC SIGN MEANINGS - ALL 85 CLASSES
# =====================================================

sign_meanings = {

    "ALL_MOTOR_VEHICLE_PROHIBITED":
        "Entry of all motor vehicles is prohibited.",

    "AXLE_LOAD_LIMIT":
        "Vehicles exceeding the permitted axle load are not allowed.",

    "BARRIER_AHEAD":
        "A barrier or gate is ahead. Slow down and be prepared to stop.",

    "BULLOCK_AND_HANDCART_PROHIBITED":
        "Bullock carts and handcarts are not allowed on this road.",

    "BULLOCK_PROHIBITED":
        "Bullocks and bullock-drawn vehicles are prohibited.",

    "CATTLE":
        "Cattle may cross or be present on the road. Drive carefully.",

    "COMPULSARY_AHEAD":
        "Vehicles must continue straight ahead.",

    "COMPULSARY_AHEAD_OR_TURN_LEFT":
        "Vehicles must continue straight or turn left.",

    "COMPULSARY_AHEAD_OR_TURN_RIGHT":
        "Vehicles must continue straight or turn right.",

    "COMPULSARY_CYCLE_TRACK":
        "This road or lane is reserved for bicycles.",

    "COMPULSARY_KEEP_LEFT":
        "Vehicles must keep to the left side of the road.",

    "COMPULSARY_KEEP_RIGHT":
        "Vehicles must keep to the right side of the road.",

    "COMPULSARY_MINIMUM_SPEED":
        "Vehicles must maintain at least the minimum speed indicated.",

    "COMPULSARY_SOUND_HORN":
        "Drivers must sound their horn where indicated.",

    "COMPULSARY_TURN_LEFT":
        "Vehicles must turn left.",

    "COMPULSARY_TURN_LEFT_AHEAD":
        "Vehicles must follow the compulsory left-turn direction ahead.",

    "COMPULSARY_TURN_RIGHT":
        "Vehicles must turn right.",

    "COMPULSARY_TURN_RIGHT_AHEAD":
        "Vehicles must follow the compulsory right-turn direction ahead.",

    "CROSS_ROAD":
        "A crossroad intersection is ahead. Watch for traffic from both sides.",

    "CYCLE_CROSSING":
        "A bicycle crossing is ahead. Watch for cyclists.",

    "CYCLE_PROHIBITED":
        "Bicycles are not allowed on this road.",

    "DANGEROUS_DIP":
        "A sudden dip in the road is ahead. Reduce speed.",

    "DIRECTION":
        "Indicates the direction to follow to reach the indicated destination.",

    "FALLING_ROCKS":
        "There is a risk of falling rocks. Drive carefully.",

    "FERRY":
        "A ferry crossing is available ahead.",

    "GAP_IN_MEDIAN":
        "There is a gap in the road divider ahead. Watch for turning traffic.",

    "GIVE_WAY":
        "Slow down and give priority to traffic on the main road.",

    "GUARDED_LEVEL_CROSSING":
        "A railway level crossing with a gate or barrier is ahead.",

    "HANDCART_PROHIBITED":
        "Handcarts are not allowed on this road.",

    "HEIGHT_LIMIT":
        "Vehicles taller than the indicated height are not allowed.",

    "HORN_PROHIBITED":
        "Sounding horns is prohibited in this area.",

    "HUMP_OR_ROUGH_ROAD":
        "A speed breaker or rough road is ahead. Reduce speed.",

    "LEFT_HAIR_PIN_BEND":
        "A sharp hairpin bend to the left is ahead.",

    "LEFT_HAND_CURVE":
        "The road curves to the left ahead.",

    "LEFT_REVERSE_BEND":
        "A series of reverse bends begins with a left turn.",

    "LEFT_TURN_PROHIBITED":
        "Turning left is prohibited.",

    "LENGTH_LIMIT":
        "Vehicles longer than the indicated length are not allowed.",

    "LOAD_LIMIT":
        "Vehicles carrying loads exceeding the indicated weight are prohibited.",

    "LOOSE_GRAVEL":
        "Loose gravel is present on the road. Drive carefully.",

    "MEN_AT_WORK":
        "Road construction or maintenance work is taking place ahead.",

    "NARROW_BRIDGE":
        "A narrow bridge is ahead. Slow down and proceed carefully.",

    "NARROW_ROAD_AHEAD":
        "The road becomes narrower ahead.",

    "NO_ENTRY":
        "Vehicles are not allowed to enter this road.",

    "NO_PARKING":
        "Parking vehicles is prohibited in this area.",

    "NO_STOPPING_OR_STANDING":
        "Stopping or standing vehicles is prohibited in this area.",

    "OVERTAKING_PROHIBITED":
        "Overtaking other vehicles is prohibited.",

    "PASS_EITHER_SIDE":
        "Vehicles may pass the obstruction from either the left or right side.",

    "PEDESTRIAN_CROSSING":
        "A pedestrian crossing is ahead. Watch for people crossing the road.",

    "PEDESTRIAN_PROHIBITED":
        "Pedestrians are not allowed on this road.",

    "PRIORITY_FOR_ONCOMING_VEHICLES":
        "Give priority to vehicles approaching from the opposite direction.",

    "QUAY_SIDE_OR_RIVER_BANK":
        "The road runs alongside a riverbank or waterside. Drive carefully.",

    "RESTRICTION_ENDS":
        "The previously indicated road restriction ends here.",

    "RIGHT_HAIR_PIN_BEND":
        "A sharp hairpin bend to the right is ahead.",

    "RIGHT_HAND_CURVE":
        "The road curves to the right ahead.",

    "RIGHT_REVERSE_BEND":
        "A series of reverse bends begins with a right turn.",

    "RIGHT_TURN_PROHIBITED":
        "Turning right is prohibited.",

    "ROAD_WIDENS_AHEAD":
        "The road becomes wider ahead.",

    "ROUNDABOUT":
        "A roundabout is ahead. Follow the correct direction of traffic.",

    "SCHOOL_AHEAD":
        "A school zone is ahead. Watch for children and reduce speed.",

    "SIDE_ROAD_LEFT":
        "A side road joins the main road from the left.",

    "SIDE_ROAD_RIGHT":
        "A side road joins the main road from the right.",

    "SLIPPERY_ROAD":
        "The road may be slippery. Reduce speed and avoid sudden braking.",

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
        "A steep uphill road is ahead.",

    "STEEP_DESCENT":
        "A steep downhill road is ahead. Control your speed.",

    "STOP":
        "Vehicles must come to a complete stop before proceeding.",

    "STRAIGHT_PROHIBITED":
        "Proceeding straight ahead is prohibited.",

    "TONGA_PROHIBITED":
        "Tongas or horse-drawn carriages are not allowed on this road.",

    "TRAFFIC_SIGNAL":
        "Traffic signals are ahead. Be prepared to stop.",

    "TRUCK_PROHIBITED":
        "Trucks are not allowed on this road.",

    "TURN_RIGHT":
        "A right turn is indicated or permitted at the junction.",

    "T_INTERSECTION":
        "A T-shaped road intersection is ahead.",

    "UNGUARDED_LEVEL_CROSSING":
        "An unguarded railway level crossing is ahead. Stop, look and proceed only when safe.",

    "U_TURN_PROHIBITED":
        "Making a U-turn is prohibited.",

    "WIDTH_LIMIT":
        "Vehicles wider than the indicated width are not allowed.",

    "Y_INTERSECTION":
        "A Y-shaped road intersection is ahead. Choose the appropriate direction."
}


def get_sign_meaning(sign_name):

    return sign_meanings.get(
        sign_name,
        "Meaning is not available for this traffic sign."
    )


# =====================================================
# 6. IMAGE PREPROCESSING
# =====================================================

def preprocess_image(image):

    image = image.convert("RGB")

    image = image.resize(
        IMAGE_SIZE,
        Image.Resampling.LANCZOS
    )

    return np.asarray(
        image,
        dtype=np.float32
    )


def preprocess_batch(images):

    processed_images = [
        preprocess_image(image)
        for image in images
    ]

    return np.stack(processed_images, axis=0)


# =====================================================
# 7. BATCH PREDICTION
# =====================================================

def predict_batch(images):

    if not images:
        return []

    processed_batch = preprocess_batch(images)

    predictions = model.predict(
        processed_batch,
        batch_size=PREDICTION_BATCH_SIZE,
        verbose=0
    )

    results = []

    for image_index in range(len(images)):

        probabilities = predictions[image_index]

        predicted_index = int(np.argmax(probabilities))

        predicted_class = class_names[predicted_index]

        confidence = float(probabilities[predicted_index])

        top_indices = np.argsort(probabilities)[::-1][:3]

        top_predictions = [
            {
                "sign": class_names[int(index)],
                "confidence": float(probabilities[index])
            }
            for index in top_indices
        ]

        results.append({
            "predicted_class": predicted_class,
            "confidence": confidence,
            "top_predictions": top_predictions,
            "processed_image": processed_batch[
                image_index:image_index + 1
            ],
            "class_index": predicted_index
        })

    return results


# =====================================================
# 8. GRAD-CAM
# =====================================================

@st.cache_resource
def load_gradcam_model():

    target_layer = model.get_layer(GRAD_CAM_LAYER)

    return tf.keras.Model(
        inputs=model.inputs,
        outputs=[
            target_layer.output,
            model.output
        ]
    )


def generate_gradcam(processed_image, class_index):

    try:

        grad_model = load_gradcam_model()

        input_tensor = tf.convert_to_tensor(
            processed_image,
            dtype=tf.float32
        )

        with tf.GradientTape() as tape:

            conv_outputs, predictions = grad_model(
                input_tensor,
                training=False
            )

            class_score = predictions[:, class_index]

        gradients = tape.gradient(
            class_score,
            conv_outputs
        )

        if gradients is None:
            return None

        pooled_gradients = tf.reduce_mean(
            gradients,
            axis=(0, 1, 2)
        )

        conv_outputs = conv_outputs[0]

        heatmap = tf.reduce_sum(
            conv_outputs * pooled_gradients,
            axis=-1
        )

        heatmap = tf.maximum(heatmap, 0)

        max_value = float(tf.reduce_max(heatmap).numpy())

        if max_value <= 1e-8:
            return None

        heatmap = (heatmap / max_value).numpy()

        heatmap = cv2.resize(
            heatmap,
            IMAGE_SIZE,
            interpolation=cv2.INTER_CUBIC
        )

        heatmap = np.clip(heatmap, 0, 1)

        heatmap_uint8 = np.uint8(255 * heatmap)

        heatmap_color = cv2.applyColorMap(
            heatmap_uint8,
            cv2.COLORMAP_TURBO
        )

        heatmap_color = cv2.cvtColor(
            heatmap_color,
            cv2.COLOR_BGR2RGB
        )

        original = np.uint8(
            np.clip(processed_image[0], 0, 255)
        )

        overlay = cv2.addWeighted(
            original,
            0.75,
            heatmap_color,
            0.25,
            0
        )

        return overlay

    except Exception as error:

        st.warning(
            f"Grad-CAM could not be generated: {error}"
        )

        return None


# =====================================================
# 9. LIVE CAMERA PROCESSING - CORRECTED
# =====================================================

# Keep camera state persistent during Streamlit reruns.
# This prevents the camera prediction from being reset
# every time the page refreshes.

@st.cache_resource
def get_camera_shared_state():

    return {
        "sign": None,
        "confidence": 0.0,
        "meaning": "",
        "last_prediction_time": 0.0,
        "error": None,
        "processing": False,
        "lock": threading.Lock()
    }


camera_state = get_camera_shared_state()
camera_lock = camera_state["lock"]


def process_camera_frame(frame):

    image = frame.to_ndarray(format="bgr24")

    current_time = time.monotonic()

    should_predict = False

    # Check whether a prediction can be performed.
    with camera_lock:

        if (
            current_time - camera_state["last_prediction_time"] >= 1.0
            and not camera_state["processing"]
        ):

            camera_state["last_prediction_time"] = current_time
            camera_state["processing"] = True
            should_predict = True

    if should_predict:

        try:

            height, width = image.shape[:2]

            side = int(min(height, width) * 0.80)

            x1 = max(0, (width - side) // 2)
            y1 = max(0, (height - side) // 2)

            crop = image[
                y1:y1 + side,
                x1:x1 + side
            ]

            rgb_image = cv2.cvtColor(
                crop,
                cv2.COLOR_BGR2RGB
            )

            pil_image = Image.fromarray(rgb_image)

            result = predict_batch([pil_image])[0]

            with camera_lock:

                camera_state["sign"] = result["predicted_class"]

                camera_state["confidence"] = result["confidence"]

                camera_state["meaning"] = get_sign_meaning(
                    result["predicted_class"]
                )

                camera_state["error"] = None

        except Exception as error:

            with camera_lock:

                camera_state["error"] = str(error)

        finally:

            with camera_lock:
                camera_state["processing"] = False

    # Read the latest prediction safely.
    with camera_lock:

        sign = camera_state["sign"]
        confidence = camera_state["confidence"]

    # Display prediction on the camera frame.
    if sign is not None:

        label = (
            f"{sign.replace('_', ' ')} | "
            f"{confidence * 100:.1f}%"
        )

        cv2.putText(
            image,
            label,
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )

    return av.VideoFrame.from_ndarray(
        image,
        format="bgr24"
    )


# =====================================================
# 10. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title("🚦 Traffic AI")

st.sidebar.write(
    "Traffic Sign Recognition System"
)

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Home",
        "Live Detection",
        "History",
        "Location History",
        "Analytics"
    ]
)

st.sidebar.markdown("---")

st.sidebar.caption("AI Traffic Sign Recognition")

st.sidebar.caption(
    f"CNN V2 Model | {len(class_names)} Classes"
)


# =====================================================
# 11. HOME PAGE
# =====================================================

if page == "Home":

    st.markdown(
        '<div class="main-title">'
        'AI Traffic Sign Recognition'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Upload traffic sign images and identify them using a '
        'Convolutional Neural Network.'
        '</div>',
        unsafe_allow_html=True
    )

    st.write("")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("""
        <div class="info-card">
            <h3>📷 Image Recognition</h3>
            <p>Upload one or multiple traffic sign images.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown("""
        <div class="info-card">
            <h3>🧠 CNN Prediction</h3>
            <p>Identify traffic signs using the trained CNN model.</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:

        st.markdown("""
        <div class="info-card">
            <h3>🔥 Grad-CAM</h3>
            <p>Visualise the image regions influencing the prediction.</p>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    st.subheader("📷 Upload Traffic Sign Images")

    uploaded_files = st.file_uploader(
        "Choose one or multiple traffic sign images",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key="traffic_image_uploader"
    )

    if uploaded_files:

        st.success(
            f"{len(uploaded_files)} image(s) uploaded successfully!"
        )

        if st.button(
            "🔍 Analyse All Images",
            type="primary",
            use_container_width=True
        ):

            valid_images = []
            valid_files = []
            valid_image_bytes = []

            with st.spinner("Preparing uploaded images..."):

                for uploaded_file in uploaded_files:

                    try:

                        image_bytes = uploaded_file.getvalue()

                        image = Image.open(
                            io.BytesIO(image_bytes)
                        ).convert("RGB")

                        valid_images.append(image)
                        valid_files.append(uploaded_file)
                        valid_image_bytes.append(image_bytes)

                    except Exception as error:

                        st.error(
                            f"Unable to open {uploaded_file.name}: {error}"
                        )

            if not valid_images:

                st.error(
                    "No valid images available for analysis."
                )

            else:

                try:

                    with st.spinner(
                        f"Analysing {len(valid_images)} images with the CNN..."
                    ):

                        batch_results = predict_batch(valid_images)

                except Exception as error:

                    st.error(
                        f"Batch prediction failed: {error}"
                    )

                    batch_results = []

                if batch_results:

                    st.success(
                        f"Successfully analysed {len(batch_results)} image(s)!"
                    )

                    for i, result in enumerate(batch_results):

                        uploaded_file = valid_files[i]
                        image = valid_images[i]
                        image_bytes = valid_image_bytes[i]

                        predicted_class = result["predicted_class"]
                        confidence = result["confidence"]
                        top_predictions = result["top_predictions"]
                        processed_image = result["processed_image"]
                        class_index = result["class_index"]

                        st.divider()

                        st.subheader(
                            f"Image {i + 1}: {uploaded_file.name}"
                        )

                        image_col, result_col = st.columns(2)

                        with image_col:

                            st.image(
                                image,
                                caption="Uploaded Traffic Sign",
                                use_container_width=True
                            )

                        with result_col:

                            st.markdown("### Prediction")

                            st.success(
                                f"Predicted Sign: {predicted_class}"
                            )

                            st.metric(
                                "Confidence",
                                f"{confidence * 100:.2f}%"
                            )

                            st.write(
                                get_sign_meaning(predicted_class)
                            )

                            if confidence < CONFIDENCE_THRESHOLD:

                                st.warning(
                                    "The model has relatively low confidence. "
                                    "Please verify this prediction."
                                )

                            st.markdown("### Top 3 Predictions")

                            for item in top_predictions:

                                st.write(
                                    f"**{item['sign']}** — "
                                    f"{item['confidence'] * 100:.2f}%"
                                )

                        save_prediction(
                            uploaded_file.name,
                            predicted_class,
                            confidence,
                            image_bytes
                        )

                        st.markdown("### 🔥 Grad-CAM Visualisation")

                        gradcam_image = generate_gradcam(
                            processed_image,
                            class_index
                        )

                        if gradcam_image is not None:

                            st.image(
                                gradcam_image,
                                caption=f"Grad-CAM Overlay: {predicted_class}",
                                use_container_width=True
                            )

                        else:

                            st.info(
                                "Grad-CAM is unavailable for this image."
                            )

                    st.divider()

                    st.success(
                        "All successful predictions have been saved "
                        "individually to Prediction History."
                    )


# =====================================================
# 12. LIVE DETECTION PAGE - CORRECTED
# =====================================================

elif page == "Live Detection":

    st.markdown(
        '<div class="main-title">Live Detection</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Live location, camera traffic sign recognition '
        'and voice assistance.'
        '</div>',
        unsafe_allow_html=True
    )

    # -------------------------------------------------
    # LIVE GPS LOCATION
    # -------------------------------------------------

    st.subheader("📍 Live Location")

    try:

        location = streamlit_geolocation()

    except Exception as error:

        location = None

        st.error(
            f"Location service could not start: {error}"
        )

    latitude = None
    longitude = None
    accuracy = None

    if isinstance(location, dict):

        latitude = location.get("latitude")
        longitude = location.get("longitude")
        accuracy = location.get("accuracy")

    if latitude is not None and longitude is not None:

        st.success("Current location detected!")

        gps_col1, gps_col2 = st.columns(2)

        with gps_col1:

            st.metric(
                "Latitude",
                f"{latitude:.6f}"
            )

        with gps_col2:

            st.metric(
                "Longitude",
                f"{longitude:.6f}"
            )

        st.map(pd.DataFrame({
            "lat": [latitude],
            "lon": [longitude]
        }))

        if accuracy is not None:

            st.caption(
                f"Reported location accuracy: approximately "
                f"{accuracy:.1f} metres"
            )

    else:

        st.warning(
            "Location not detected. Allow location permission "
            "in your browser. Location access requires localhost "
            "or a secure HTTPS connection."
        )

    st.divider()

    # -------------------------------------------------
    # LIVE CAMERA
    # -------------------------------------------------

    st.subheader("📷 Live Camera Traffic Sign Recognition")

    st.write(
        "Click the START button below to activate your camera. "
        "Hold a traffic sign clearly in the center of the frame. "
        "Keep it steady and well lit."
    )

    camera_context = webrtc_streamer(
        key="traffic-sign-camera",
        mode=WebRtcMode.SENDRECV,
        video_frame_callback=process_camera_frame,
        media_stream_constraints={
            "video": True,
            "audio": False
        },
        async_processing=True,
        rtc_configuration={
            "iceServers": [
                {"urls": ["stun:stun.l.google.com:19302"]}
            ]
        }
    )

    # Refresh the prediction display only while the camera is running.
    # This avoids repeatedly refreshing the page before START is clicked.

    if camera_context.state.playing:

        st_autorefresh(
            interval=2000,
            limit=None,
            key="live_camera_prediction_refresh"
        )

    with camera_lock:

        detected_sign = camera_state["sign"]
        detected_confidence = camera_state["confidence"]
        detected_meaning = camera_state["meaning"]
        camera_error = camera_state["error"]

    if camera_context.state.playing:

        st.success("Live camera is running.")

    else:

        st.info(
            "Camera is not running. Click START in the camera panel "
            "to begin live detection."
        )

    if camera_error:

        st.error(
            f"Camera prediction error: {camera_error}"
        )

    if detected_sign is not None:

        st.divider()

        st.subheader("Prediction")

        st.success(
            f"Detected Sign: {detected_sign.replace('_', ' ')}"
        )

        st.metric(
            "Confidence",
            f"{detected_confidence * 100:.2f}%"
        )

        st.write(
            f"**Meaning:** {detected_meaning}"
        )

        if detected_confidence < CONFIDENCE_THRESHOLD:

            st.warning(
                "The model confidence is low. Keep the sign clearly "
                "visible and verify the result."
            )

        # -------------------------------------------------
        # VOICE ASSISTANCE
        # -------------------------------------------------

        st.subheader("🔊 Voice Assistance")

        spoken_text = (
            f"{detected_sign.replace('_', ' ')}. "
            f"{detected_meaning}"
        )

        safe_spoken_text = json.dumps(spoken_text)

        components.html(
            f"""
            <button id="speakSign"
                style="background:#1769aa;color:white;border:0;
                padding:12px 20px;border-radius:8px;
                font-size:16px;cursor:pointer;">
                🔊 Speak Sign and Meaning
            </button>

            <script>
                document.getElementById("speakSign")
                    .addEventListener("click", function() {{

                        if (!("speechSynthesis" in window)) {{
                            alert("Speech is not supported by this browser.");
                            return;
                        }}

                        window.speechSynthesis.cancel();

                        const message = new SpeechSynthesisUtterance(
                            {safe_spoken_text}
                        );

                        message.lang = "en-IN";
                        message.rate = 0.9;
                        message.pitch = 1;

                        window.speechSynthesis.speak(message);
                    }});
            </script>
            """,
            height=55
        )

        # -------------------------------------------------
        # SAVE GPS-TAGGED DETECTION
        # -------------------------------------------------

        if st.button(
            "Save Detection with Current GPS Location",
            type="primary",
            use_container_width=True
        ):

            if latitude is None or longitude is None:

                st.error(
                    "GPS location is unavailable. Allow location "
                    "permission before saving."
                )

            elif detected_confidence < CONFIDENCE_THRESHOLD:

                st.warning(
                    "Prediction confidence is low. Verify the sign "
                    "before saving this record."
                )

            else:

                save_live_detection(
                    detected_sign,
                    detected_confidence,
                    latitude,
                    longitude,
                    accuracy
                )

                st.success(
                    "Detection and GPS location saved successfully!"
                )

                st.info(
                    "Open Location History to view the saved record."
                )

    else:

        st.info(
            "Start the camera and position a traffic sign clearly "
            "in the center to receive a prediction."
        )

    st.warning(
        "Educational prototype for stationary testing only. "
        "Do not operate the camera or rely on predictions while driving."
    )


# =====================================================
# 13. HISTORY PAGE
# =====================================================

elif page == "History":

    st.markdown(
        '<div class="main-title">Prediction History</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'View your previously analysed traffic sign images.'
        '</div>',
        unsafe_allow_html=True
    )

    history = get_history()

    if history.empty:

        st.info(
            "No prediction history available. "
            "Upload an image from the Home page first."
        )

    else:

        st.metric("Total Predictions", len(history))

        st.subheader("Previous Predictions")

        display_history = history.drop(
            columns=["image"],
            errors="ignore"
        )

        st.dataframe(
            display_history,
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        st.subheader("Check a Prediction")

        selected_id = st.selectbox(
            "Select prediction ID",
            history["id"].tolist()
        )

        selected_record = history[
            history["id"] == selected_id
        ].iloc[0]

        if selected_record["image"] is not None:

            try:

                historical_image = Image.open(
                    io.BytesIO(selected_record["image"])
                )

                st.image(
                    historical_image,
                    caption=selected_record["file_name"],
                    width=300
                )

            except Exception as error:

                st.warning(
                    f"Could not display saved image: {error}"
                )

        st.write(
            f"**Predicted sign:** "
            f"{selected_record['predicted_sign']}"
        )

        st.write(
            f"**Confidence:** "
            f"{selected_record['confidence'] * 100:.2f}%"
        )

        st.write(
            f"**Date:** {selected_record['upload_date']}"
        )

        st.subheader("Enter Actual Sign")

        st.caption(
            "Add the correct label when you know it. "
            "This helps calculate accuracy using labelled records."
        )

        actual_options = ["Not verified"] + class_names

        current_actual = selected_record["actual_sign"]

        if current_actual in class_names:
            default_index = actual_options.index(current_actual)
        else:
            default_index = 0

        actual_label = st.selectbox(
            "Actual traffic sign",
            actual_options,
            index=default_index
        )

        if st.button("Save Actual Label"):

            if actual_label == "Not verified":

                update_actual_label(selected_id, None)

            else:

                update_actual_label(selected_id, actual_label)

            st.success("Actual label updated.")

            st.rerun()


# =====================================================
# 14. LOCATION HISTORY PAGE
# =====================================================

elif page == "Location History":

    st.markdown(
        '<div class="main-title">'
        'Location-Based Detection History'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Review previously saved camera predictions with GPS coordinates.'
        '</div>',
        unsafe_allow_html=True
    )

    detections = get_live_detections()

    if detections.empty:

        st.info(
            "No GPS-tagged detections are currently available. "
            "Start Live Detection, allow location access, and save "
            "a camera prediction with GPS."
        )

    else:

        located = detections.dropna(
            subset=["latitude", "longitude"]
        ).copy()

        st.metric(
            "Saved GPS-Tagged Detections",
            len(located)
        )

        if not located.empty:

            st.subheader("Detection Map")

            map_data = located.rename(
                columns={
                    "latitude": "lat",
                    "longitude": "lon"
                }
            )[["lat", "lon"]]

            st.map(map_data)

            st.subheader("Saved Detections")

            columns_to_show = [
                "detected_at",
                "predicted_sign",
                "confidence",
                "latitude",
                "longitude",
                "location_accuracy"
            ]

            display_df = located[
                columns_to_show
            ].copy()

            display_df["confidence"] = (
                display_df["confidence"] * 100
            ).round(2).astype(str) + "%"

            st.dataframe(
                display_df,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info(
                "No saved detections contain valid GPS coordinates."
            )


# =====================================================
# 15. ANALYTICS PAGE
# =====================================================

elif page == "Analytics":

    st.markdown(
        '<div class="main-title">Prediction Analytics</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Understand prediction activity and model results.'
        '</div>',
        unsafe_allow_html=True
    )

    history = get_history()

    if history.empty:

        st.info(
            "Analytics will appear after you analyse images."
        )

    else:

        total_predictions = len(history)

        unique_signs = history[
            "predicted_sign"
        ].nunique()

        average_confidence = history[
            "confidence"
        ].mean() * 100

        labelled_records = history[
            history["actual_sign"].notna()
        ]

        if len(labelled_records) > 0:

            correct_records = labelled_records[
                labelled_records["predicted_sign"]
                == labelled_records["actual_sign"]
            ]

            accuracy = (
                len(correct_records) / len(labelled_records)
            ) * 100

        else:

            correct_records = labelled_records
            accuracy = None

        col1, col2, col3, col4 = st.columns(4)

        with col1:

            st.metric(
                "Total Predictions",
                total_predictions
            )

        with col2:

            st.metric(
                "Unique Signs",
                unique_signs
            )

        with col3:

            st.metric(
                "Average Confidence",
                f"{average_confidence:.2f}%"
            )

        with col4:

            if accuracy is not None:

                st.metric(
                    "Labelled Accuracy",
                    f"{accuracy:.2f}%"
                )

            else:

                st.metric(
                    "Labelled Accuracy",
                    "Not available"
                )

        st.divider()

        st.subheader("Traffic Sign Distribution")

        sign_counts = history[
            "predicted_sign"
        ].value_counts()

        fig, ax = plt.subplots(figsize=(10, 5))

        sign_counts.plot(
            kind="bar",
            ax=ax
        )

        ax.set_xlabel("Traffic Signs")
        ax.set_ylabel("Number of Predictions")
        ax.set_title("Predicted Traffic Sign Distribution")

        plt.xticks(
            rotation=45,
            ha="right"
        )

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.divider()

        st.subheader("Confidence Analysis")

        fig, ax = plt.subplots(figsize=(9, 4))

        ax.hist(
            history["confidence"] * 100,
            bins=10,
            edgecolor="black"
        )

        ax.set_xlabel("Confidence (%)")
        ax.set_ylabel("Number of Predictions")
        ax.set_title("Prediction Confidence Distribution")

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.divider()

        st.subheader("Daily Prediction Activity")

        history_dates = pd.to_datetime(
            history["upload_date"],
            errors="coerce"
        )

        daily_counts = (
            history.assign(
                upload_day=history_dates.dt.date
            )
            .dropna(subset=["upload_day"])
            .groupby("upload_day")
            .size()
        )

        fig, ax = plt.subplots(figsize=(9, 4))

        daily_counts.plot(
            kind="line",
            marker="o",
            ax=ax
        )

        ax.set_xlabel("Date")
        ax.set_ylabel("Number of Predictions")
        ax.set_title("Daily Prediction Activity")

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.divider()

        st.subheader("Accuracy Information")

        if accuracy is not None:

            st.write(
                f"Correct predictions: {len(correct_records)}"
            )

            st.write(
                f"Records with actual labels: {len(labelled_records)}"
            )

            st.write(
                f"Accuracy on labelled records: {accuracy:.2f}%"
            )

        else:

            st.info(
                "Accuracy cannot be calculated yet. "
                "Add actual labels to prediction records in History."
            )


# =====================================================
# 16. ABOUT SECTION
# =====================================================

st.sidebar.markdown("---")

with st.sidebar.expander("About this project"):

    st.write(
        "An AI-based Traffic Sign Recognition System "
        "using a Convolutional Neural Network."
    )

    st.write("Model: CNN V2")
    st.write("Input size: 128 × 128")
    st.write(f"Number of classes: {len(class_names)}")
    st.write("Visualisation: Grad-CAM")
    st.write("Prediction mode: Image upload and live camera")
    st.write(
        "Additional features: Prediction history, GPS-tagged "
        "camera detections and analytics"
    )