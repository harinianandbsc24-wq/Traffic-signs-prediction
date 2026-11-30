
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import sqlite3
import io
import cv2
import pandas as pd
import matplotlib.pyplot as plt
import av
import json as json_module
import streamlit.components.v1 as components

try:
    from streamlit_geolocation import streamlit_geolocation
except ImportError:
    streamlit_geolocation = None

from pathlib import Path
from datetime import datetime
from PIL import Image
from streamlit_webrtc import webrtc_streamer, WebRtcMode


# =====================================================
# 1. PROJECT PATHS AND SETTINGS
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
# 2. PAGE CONFIGURATION AND DESIGN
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


def save_live_detection(
    sign_name,
    confidence,
    latitude,
    longitude,
    accuracy=None
):

    connection = sqlite3.connect(
        DATABASE_PATH,
        timeout=10
    )

    connection.execute("""
        INSERT INTO live_detections
        (
            detected_at,
            predicted_sign,
            confidence,
            latitude,
            longitude,
            location_accuracy
        )
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        str(sign_name),
        float(confidence),
        float(latitude) if latitude is not None else None,
        float(longitude) if longitude is not None else None,
        float(accuracy) if accuracy is not None else None
    ))

    connection.commit()
    connection.close()


def get_live_detections():

    connection = sqlite3.connect(DATABASE_PATH)

    df = pd.read_sql_query(
        "SELECT * FROM live_detections ORDER BY id DESC",
        connection
    )

    connection.close()

    return df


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
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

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
            names = [
                data[str(i)]
                for i in range(len(data))
            ]

        except KeyError:
            names = list(data.values())

    elif isinstance(data, list):

        names = data

    else:

        raise ValueError(
            "Unsupported class names JSON format."
        )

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
# 5. TRAFFIC SIGN MEANINGS
# =====================================================

sign_meanings = {

    "SPEED_LIMIT_30":
        "Indicates that the maximum permitted speed is 30 km/h.",

    "SPEED_LIMIT_60":
        "Indicates that the maximum permitted speed is 60 km/h.",

    "STOP":
        "Vehicles must come to a complete stop.",

    "NO_ENTRY":
        "Vehicles are not allowed to enter this road.",

    "NO_PARKING":
        "Parking is prohibited in this area.",

    "NO_U_TURN":
        "Making a U-turn is prohibited.",

    "NO_OVERTAKING":
        "Overtaking other vehicles is prohibited.",

    "GIVE_WAY":
        "Give priority to traffic on the main road.",

    "PEDESTRIAN_CROSSING":
        "Indicates a pedestrian crossing area.",

    "SCHOOL_AHEAD":
        "Indicates a school zone. Drive carefully.",

    "ROUNDABOUT":
        "Indicates a roundabout ahead.",

    "ROAD_WORK":
        "Road maintenance or construction work is ahead.",

    "SLIPPERY_ROAD":
        "The road may be slippery. Drive carefully.",

    "TRAFFIC_SIGNALS":
        "Traffic signals are ahead.",

    "ROAD_NARROWS":
        "The width of the road becomes narrower ahead."
}


def get_sign_meaning(sign_name):

    if sign_name in sign_meanings:
        return sign_meanings[sign_name]

    readable_name = sign_name.replace("_", " ").title()

    return (
        f"This traffic sign represents {readable_name}. "
        "Please follow the applicable road rules and traffic instructions."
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

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    # The trained model already contains its Rescaling layer.
    # Do not divide by 255 again.

    return image_array


def preprocess_batch(images):

    processed_images = [
        preprocess_image(image)
        for image in images
    ]

    return np.stack(processed_images, axis=0)


# =====================================================
# 7. BATCH PREDICTION FUNCTION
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

        predicted_index = int(
            np.argmax(probabilities)
        )

        predicted_class = class_names[predicted_index]

        confidence = float(
            probabilities[predicted_index]
        )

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
# 8. LIVE CAMERA PROCESSOR
# =====================================================

class TrafficSignVideoProcessor:

    def __init__(self):

        self.frame_count = 0

        self.last_prediction = None
        self.last_confidence = 0.0
        self.last_top_predictions = []

    def recv(self, frame):

        image = frame.to_ndarray(
            format="bgr24"
        )

        height, width = image.shape[:2]

        # Analyse a larger central region.
        # This is a single-region classifier, not a
        # multiple-object detector.

        crop_size = int(
            min(height, width) * 0.85
        )

        center_x = width // 2
        center_y = height // 2

        x1 = max(
            0,
            center_x - crop_size // 2
        )

        y1 = max(
            0,
            center_y - crop_size // 2
        )

        x2 = min(
            width,
            center_x + crop_size // 2
        )

        y2 = min(
            height,
            center_y + crop_size // 2
        )

        sign_crop = image[y1:y2, x1:x2]

        self.frame_count += 1

        try:

            # Predict every fifth frame to reduce CPU load.

            if self.frame_count % 5 == 0:

                rgb_crop = cv2.cvtColor(
                    sign_crop,
                    cv2.COLOR_BGR2RGB
                )

                pil_image = Image.fromarray(
                    rgb_crop
                )

                processed_image = preprocess_image(
                    pil_image
                )

                input_array = np.expand_dims(
                    processed_image,
                    axis=0
                )

                predictions = model.predict(
                    input_array,
                    verbose=0
                )[0]

                predicted_index = int(
                    np.argmax(predictions)
                )

                self.last_prediction = class_names[
                    predicted_index
                ]

                self.last_confidence = float(
                    predictions[predicted_index]
                )

                top_indices = np.argsort(
                    predictions
                )[::-1][:3]

                self.last_top_predictions = [
                    (
                        class_names[int(index)],
                        float(predictions[index])
                    )
                    for index in top_indices
                ]

            # Draw the central analysis area.

            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            if self.last_prediction is not None:

                label = (
                    f"{self.last_prediction}: "
                    f"{self.last_confidence * 100:.2f}%"
                )

                label_color = (
                    (0, 255, 0)
                    if self.last_confidence >= CONFIDENCE_THRESHOLD
                    else (0, 165, 255)
                )

                cv2.putText(
                    image,
                    label,
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    label_color,
                    2
                )

                for i, (sign_name, probability) in enumerate(
                    self.last_top_predictions
                ):

                    top_label = (
                        f"{i + 1}. {sign_name}: "
                        f"{probability * 100:.2f}%"
                    )

                    cv2.putText(
                        image,
                        top_label,
                        (20, 75 + i * 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (255, 255, 255),
                        2
                    )

            else:

                cv2.putText(
                    image,
                    "Waiting for prediction...",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2
                )

        except Exception as error:

            print(
                f"Camera prediction error: {error}"
            )

            cv2.putText(
                image,
                "Prediction unavailable",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 255),
                2
            )

        return av.VideoFrame.from_ndarray(
            image,
            format="bgr24"
        )


# =====================================================
# 9. GRAD-CAM
# =====================================================

@st.cache_resource
def load_gradcam_model():

    target_layer = model.get_layer(
        GRAD_CAM_LAYER
    )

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

        heatmap = tf.maximum(
            heatmap,
            0
        )

        max_value = float(
            tf.reduce_max(heatmap).numpy()
        )

        if max_value <= 1e-8:
            return None

        heatmap = heatmap / max_value
        heatmap = heatmap.numpy()

        heatmap = cv2.resize(
            heatmap,
            IMAGE_SIZE,
            interpolation=cv2.INTER_CUBIC
        )

        heatmap = np.clip(
            heatmap,
            0,
            1
        )

        heatmap_uint8 = np.uint8(
            255 * heatmap
        )

        heatmap_color = cv2.applyColorMap(
            heatmap_uint8,
            cv2.COLORMAP_TURBO
        )

        heatmap_color = cv2.cvtColor(
            heatmap_color,
            cv2.COLOR_BGR2RGB
        )

        original = np.uint8(
            np.clip(
                processed_image[0],
                0,
                255
            )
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

st.sidebar.caption(
    "AI Traffic Sign Recognition"
)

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

    st.subheader(
        "📷 Upload Traffic Sign Images"
    )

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

            with st.spinner(
                "Preparing uploaded images..."
            ):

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

                        batch_results = predict_batch(
                            valid_images
                        )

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

                        predicted_class = result[
                            "predicted_class"
                        ]

                        confidence = result[
                            "confidence"
                        ]

                        top_predictions = result[
                            "top_predictions"
                        ]

                        processed_image = result[
                            "processed_image"
                        ]

                        class_index = result[
                            "class_index"
                        ]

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
                                get_sign_meaning(
                                    predicted_class
                                )
                            )

                            if confidence < CONFIDENCE_THRESHOLD:

                                st.warning(
                                    "The model has relatively low confidence. "
                                    "Please verify this prediction."
                                )

                            st.markdown(
                                "### Top 3 Predictions"
                            )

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

                        st.markdown(
                            "### 🔥 Grad-CAM Visualisation"
                        )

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
# 12. LIVE DETECTION PAGE
# =====================================================

elif page == "Live Detection":

    st.markdown(
        '<div class="main-title">Live Traffic Sign Detection</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Camera classification, GPS tagging and voice assistance.</div>',
        unsafe_allow_html=True
    )

    st.divider()

    # -----------------------------------------------
    # GPS LOCATION
    # -----------------------------------------------

    st.subheader("1. Current Device Location")

    if streamlit_geolocation is None:

        st.error(
            "GPS component is not installed. "
            "Run: pip install streamlit-geolocation"
        )

        gps_location = None

    else:

        try:

            gps_location = streamlit_geolocation()

        except Exception as error:

            gps_location = None

            st.warning(
                f"Could not read browser location: {error}"
            )

    if (
        isinstance(gps_location, dict)
        and gps_location.get("latitude") is not None
        and gps_location.get("longitude") is not None
    ):

        st.session_state["live_gps"] = {

            "latitude": float(
                gps_location["latitude"]
            ),

            "longitude": float(
                gps_location["longitude"]
            ),

            "accuracy": gps_location.get("accuracy")
        }

    saved_gps = st.session_state.get("live_gps")

    if saved_gps:

        gps_col1, gps_col2, gps_col3 = st.columns(3)

        gps_col1.metric(
            "Latitude",
            f"{saved_gps['latitude']:.6f}"
        )

        gps_col2.metric(
            "Longitude",
            f"{saved_gps['longitude']:.6f}"
        )

        if saved_gps.get("accuracy") is not None:

            gps_col3.metric(
                "GPS Accuracy",
                f"±{float(saved_gps['accuracy']):.1f} m"
            )

        st.caption(
            "Location is used to tag detections saved in this app. "
            "Browser location permission is required."
        )

    else:

        st.info(
            "Allow location access in your browser. "
            "GPS may require HTTPS or localhost."
        )

    st.divider()

    # -----------------------------------------------
    # LIVE CAMERA
    # -----------------------------------------------

    st.subheader("2. Live Camera")

    st.info(
        "The current CNN analyses one central region of the camera image. "
        "It does not yet locate and count several separate signs in a full scene. "
        "A dedicated object-detection model is required for that feature."
    )

    ctx = webrtc_streamer(
        key="traffic-sign-live-camera",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=TrafficSignVideoProcessor,
        media_stream_constraints={
            "video": True,
            "audio": False
        },
        async_processing=True
    )

    processor = (
        getattr(ctx, "video_processor", None)
        if ctx else None
    )

    latest_sign = (
        getattr(processor, "last_prediction", None)
        if processor else None
    )

    latest_confidence = (
        getattr(processor, "last_confidence", 0.0)
        if processor else 0.0
    )

    if latest_sign:

        st.success(
            f"Latest Camera Prediction: {latest_sign} "
            f"({latest_confidence * 100:.2f}%)"
        )

        meaning = get_sign_meaning(latest_sign)

        st.write(meaning)

        speak_col, save_col = st.columns(2)

        # -------------------------------------------
        # VOICE ASSISTANCE
        # -------------------------------------------

        with speak_col:

            spoken_text = (
                f"{latest_sign.replace('_', ' ').title()}. "
                f"{meaning}"
            )

            safe_text = json_module.dumps(
                spoken_text
            )

            components.html(
                f"""
                <button
                    id="speak-sign"
                    style="
                        padding:10px 16px;
                        border:0;
                        border-radius:8px;
                        background:#1769aa;
                        color:white;
                        font-weight:600;
                        cursor:pointer;
                        width:100%;
                    ">
                    🔊 Speak Latest Prediction
                </button>

                <script>
                document
                .getElementById('speak-sign')
                .addEventListener('click', function() {{

                    if (!('speechSynthesis' in window)) {{
                        alert(
                            'Voice output is not supported by this browser.'
                        );
                        return;
                    }}

                    const utterance =
                        new SpeechSynthesisUtterance(
                            {safe_text}
                        );

                    utterance.lang = 'en-IN';
                    utterance.rate = 0.9;

                    window.speechSynthesis.cancel();

                    window.speechSynthesis.speak(
                        utterance
                    );
                }});
                </script>
                """,
                height=55
            )

        # -------------------------------------------
        # SAVE GPS DETECTION
        # -------------------------------------------

        with save_col:

            if st.button(
                "📍 Save Prediction with GPS",
                type="primary",
                use_container_width=True
            ):

                current_gps = st.session_state.get(
                    "live_gps"
                )

                if not current_gps:

                    st.error(
                        "Enable location access first."
                    )

                else:

                    save_live_detection(
                        latest_sign,
                        latest_confidence,
                        current_gps["latitude"],
                        current_gps["longitude"],
                        current_gps.get("accuracy")
                    )

                    st.success(
                        "Detection saved with GPS location!"
                    )

    else:

        st.caption(
            "Start the camera and place a printed sign "
            "inside the central green rectangle."
        )

    st.warning(
        "Educational prototype for stationary testing only. "
        "Do not use while driving or rely on it for road decisions."
    )


# =====================================================
# 13. HISTORY PAGE
# =====================================================

elif page == "History":

    st.markdown(
        '<div class="main-title">'
        'Prediction History'
        '</div>',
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

        st.metric(
            "Total Predictions",
            len(history)
        )

        st.subheader(
            "Previous Predictions"
        )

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

        st.subheader(
            "Check a Prediction"
        )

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
                    io.BytesIO(
                        selected_record["image"]
                    )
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
            f"**Date:** "
            f"{selected_record['upload_date']}"
        )

        st.subheader(
            "Enter Actual Sign"
        )

        st.caption(
            "Add the correct label when you know it. "
            "This helps calculate accuracy using labelled records."
        )

        actual_options = [
            "Not verified"
        ] + class_names

        current_actual = selected_record[
            "actual_sign"
        ]

        if current_actual in class_names:

            default_index = actual_options.index(
                current_actual
            )

        else:

            default_index = 0

        actual_label = st.selectbox(
            "Actual traffic sign",
            actual_options,
            index=default_index
        )

        if st.button(
            "Save Actual Label"
        ):

            if actual_label == "Not verified":

                update_actual_label(
                    selected_id,
                    None
                )

            else:

                update_actual_label(
                    selected_id,
                    actual_label
                )

            st.success(
                "Actual label updated."
            )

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
        'Review camera predictions saved with GPS coordinates.'
        '</div>',
        unsafe_allow_html=True
    )

    detections = get_live_detections()

    if detections.empty:

        st.info(
            "No GPS-tagged detections yet. "
            "Open Live Detection, enable location, start the camera "
            "and save a prediction."
        )

    else:

        located = detections.dropna(
            subset=["latitude", "longitude"]
        ).copy()

        st.metric(
            "Saved GPS-Tagged Detections",
            len(located)
        )

        current_gps = st.session_state.get(
            "live_gps"
        )

        if not located.empty and current_gps:

            radius_km = st.slider(
                "Show detections within this distance (km)",
                0.5,
                25.0,
                5.0,
                0.5
            )

            lat1 = np.radians(
                float(current_gps["latitude"])
            )

            lon1 = np.radians(
                float(current_gps["longitude"])
            )

            lat2 = np.radians(
                located["latitude"].astype(float).to_numpy()
            )

            lon2 = np.radians(
                located["longitude"].astype(float).to_numpy()
            )

            dlat = lat2 - lat1
            dlon = lon2 - lon1

            a = (
                np.sin(dlat / 2) ** 2
                + np.cos(lat1)
                * np.cos(lat2)
                * np.sin(dlon / 2) ** 2
            )

            located["distance_km"] = (
                6371.0
                * 2
                * np.arcsin(np.sqrt(a))
            )

            nearby = located[
                located["distance_km"] <= radius_km
            ].copy()

            st.metric(
                f"Detections within {radius_km:g} km",
                len(nearby)
            )

            shown = nearby

        else:

            shown = located

            if current_gps is None:

                st.caption(
                    "Enable GPS on the Live Detection page "
                    "to filter records around your current location."
                )

        if not shown.empty:

            st.subheader("Detection Map")

            map_data = shown.rename(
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

            if "distance_km" in shown.columns:
                columns_to_show.append("distance_km")

            display_df = shown[
                columns_to_show
            ].copy()

            display_df["confidence"] = (
                display_df["confidence"] * 100
            ).round(2).astype(str) + "%"

            if "distance_km" in display_df.columns:

                display_df["distance_km"] = (
                    display_df["distance_km"].round(2)
                )

            st.dataframe(
                display_df,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info(
                "No saved detections fall within the selected radius."
            )


# =====================================================
# 15. ANALYTICS PAGE
# =====================================================

elif page == "Analytics":

    st.markdown(
        '<div class="main-title">'
        'Prediction Analytics'
        '</div>',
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

        # Prediction distribution

        st.subheader(
            "Traffic Sign Distribution"
        )

        sign_counts = history[
            "predicted_sign"
        ].value_counts()

        fig, ax = plt.subplots(
            figsize=(10, 5)
        )

        sign_counts.plot(
            kind="bar",
            ax=ax
        )

        ax.set_xlabel(
            "Traffic Signs"
        )

        ax.set_ylabel(
            "Number of Predictions"
        )

        ax.set_title(
            "Predicted Traffic Sign Distribution"
        )

        plt.xticks(
            rotation=45,
            ha="right"
        )

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

        st.divider()

        # Confidence distribution

        st.subheader(
            "Confidence Analysis"
        )

        fig, ax = plt.subplots(
            figsize=(9, 4)
        )

        ax.hist(
            history["confidence"] * 100,
            bins=10,
            edgecolor="black"
        )

        ax.set_xlabel(
            "Confidence (%)"
        )

        ax.set_ylabel(
            "Number of Predictions"
        )

        ax.set_title(
            "Prediction Confidence Distribution"
        )

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

        st.divider()

        # Daily activity

        st.subheader(
            "Daily Prediction Activity"
        )

        history_dates = pd.to_datetime(
            history["upload_date"],
            errors="coerce"
        )

        daily_counts = (
            history.assign(
                upload_day=history_dates.dt.date
            )
            .dropna(
                subset=["upload_day"]
            )
            .groupby("upload_day")
            .size()
        )

        fig, ax = plt.subplots(
            figsize=(9, 4)
        )

        daily_counts.plot(
            kind="line",
            marker="o",
            ax=ax
        )

        ax.set_xlabel(
            "Date"
        )

        ax.set_ylabel(
            "Number of Predictions"
        )

        ax.set_title(
            "Daily Prediction Activity"
        )

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

        st.divider()

        st.subheader(
            "Accuracy Information"
        )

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
    st.write("Prediction modes: Image upload and live camera testing")
    st.write("Additional features: GPS-tagged history and browser voice output")
