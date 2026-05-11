import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

# PLANT DISEASE DETECTOR — Streamlit App


st.set_page_config(
    page_title="Plant Disease Detector",
    page_icon="🌿",
    layout="wide"
)

@st.cache_resource
def load_model():
    return YOLO('runs/detect/plant_disease/weights/best.pt')

model = load_model()


# APP HEADER


st.title("🌿 Plant Disease Detector")
st.markdown("""
This app uses a **custom trained YOLOv8 model** to detect plant diseases
from leaf images in real time.

It can detect **30 different plant diseases** across Tomato, Corn, Apple,
Potato, Grape, Bell Pepper and more.
""")

st.divider()

# SIDEBAR


st.sidebar.title("⚙️ Settings")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.1,
    max_value=1.0,
    value=0.25,
    step=0.05,
    help="Lower this if nothing is detected"
)

max_detections = st.sidebar.slider(
    "Max Detections Per Image",
    min_value=1,
    max_value=10,
    value=3,
    step=1,
    help="Lower this to reduce overlapping boxes"
)

mode = st.sidebar.radio(
    "Detection Mode",
    ["📷 Upload Image", "🎥 Live Webcam"]
)

st.sidebar.divider()
st.sidebar.markdown("""
### 🧠 About This Model
- **Architecture:** YOLOv8 Nano
- **Training:** 30 epochs on CPU
- **Dataset:** 2,320 plant disease images
- **Classes:** 30 plant diseases
- **Built with:** Python, YOLOv8, Streamlit
""")

st.sidebar.divider()
st.sidebar.markdown("""
### 🌱 Detectable Diseases
- Tomato Early Blight
- Tomato Mosaic Virus
- Tomato Leaf Yellow Virus
- Corn Leaf Blight
- Corn Gray Leaf Spot
- Potato Early & Late Blight
- Apple Scab & Rust
- Grape Black Rot
- Bell Pepper Leaf Spot
- And 21 more...
""")


# DISEASE INFORMATION


disease_info = {
    'Tomato Early blight leaf'      : '⚠️ Fungal disease. Remove infected leaves immediately.',
    'Tomato leaf mosaic virus'      : '🚨 Viral disease. No cure — remove entire plant.',
    'Tomato leaf yellow virus'      : '🚨 Viral disease spread by whiteflies.',
    'Tomato leaf late blight'       : '⚠️ Serious fungal disease. Use copper fungicide.',
    'Tomato leaf bacterial spot'    : '⚠️ Bacterial disease. Avoid overhead watering.',
    'Tomato Septoria leaf spot'     : '⚠️ Fungal disease. Apply fungicide early.',
    'Tomato mold leaf'              : '⚠️ Fungal disease. Improve air circulation.',
    'Corn leaf blight'              : '⚠️ Fungal disease. Use resistant corn varieties.',
    'Corn Gray leaf spot'           : '⚠️ Fungal disease. Rotate crops annually.',
    'Corn rust leaf'                : '⚠️ Fungal disease. Apply fungicide if severe.',
    'Potato leaf early blight'      : '⚠️ Fungal disease. Remove lower infected leaves.',
    'Potato leaf late blight'       : '🚨 Serious disease that caused Irish Famine.',
    'Apple Scab Leaf'               : '⚠️ Fungal disease. Apply fungicide in spring.',
    'Apple rust leaf'               : '⚠️ Fungal disease. Remove nearby cedar trees.',
    'grape leaf black rot'          : '⚠️ Fungal disease. Remove mummified fruit.',
    'Bell_pepper leaf spot'         : '⚠️ Bacterial disease. Use copper spray.',
    'Squash Powdery mildew leaf'    : '⚠️ Fungal disease. Apply baking soda spray.',
}


# MODE 1 — IMAGE UPLOAD


if mode == "📷 Upload Image":

    st.subheader("📷 Upload a Leaf Image")
    st.markdown("Upload a photo of a plant leaf to detect diseases")

    uploaded_file = st.file_uploader(
        "Choose a leaf image",
        type=['jpg', 'jpeg', 'png'],
        help="Best results with close-up leaf photos"
    )

    if uploaded_file is not None:

        image     = Image.open(uploaded_file).convert('RGB')
        img_array = np.array(image)

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Original Image**")
            st.image(image, use_container_width=True)

        with st.spinner("Analysing leaf for diseases..."):
            results       = model(img_array, conf=confidence, iou=0.4, max_det=max_detections)
            annotated     = results[0].plot()
            annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

        with col2:
            st.markdown("**Disease Detection Results**")
            st.image(annotated_rgb, use_container_width=True)

        st.divider()
        st.subheader("📊 Detection Summary")

        boxes = results[0].boxes

        if len(boxes) == 0:
            st.info("No diseases detected. Try lowering the confidence threshold in the sidebar.")
        else:
            diseases_found = []
            healthy_found  = []

            for box in boxes:
                class_id   = int(box.cls[0])
                class_name = model.names[class_id]
                conf_score = float(box.conf[0])

                if 'leaf' in class_name.lower() and not any(
                    word in class_name.lower() for word in
                    ['blight', 'spot', 'rust', 'rot', 'mold',
                     'mildew', 'virus', 'scab', 'mosaic']
                ):
                    healthy_found.append(f"{class_name} ({conf_score:.0%})")
                else:
                    diseases_found.append((class_name, conf_score))

            if diseases_found:
                st.error(f"🚨 {len(diseases_found)} Disease(s) Detected!")
                for disease_name, conf_score in diseases_found:
                    with st.expander(f"🔴 {disease_name} — {conf_score:.0%} confidence"):
                        if disease_name in disease_info:
                            st.warning(disease_info[disease_name])
                        else:
                            st.info("Consult an agricultural expert for treatment advice.")

            if healthy_found:
                st.success(f"✅ Healthy Leaves Detected: {len(healthy_found)}")
                for h in healthy_found:
                    st.markdown(f"- 🟢 {h}")

            st.divider()
            st.subheader("📈 All Detections")
            for box in boxes:
                class_id   = int(box.cls[0])
                class_name = model.names[class_id]
                conf_score = float(box.conf[0])
                st.metric(class_name, f"{conf_score:.0%} confidence")


# MODE 2 — LIVE WEBCAM


elif mode == "🎥 Live Webcam":

    st.subheader("🎥 Live Webcam Detection")
    st.markdown("Point your webcam at a plant leaf for live disease detection")
    st.info("💡 Tip: Hold a leaf close to your webcam for best results")

    run          = st.toggle("▶️ Start Webcam")
    FRAME_WINDOW = st.image([])
    status_text  = st.empty()

    if run:
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        while run:
            success, frame = cap.read()

            if not success:
                st.error("Could not access webcam")
                break

            results       = model(frame, conf=confidence, iou=0.4, max_det=max_detections, verbose=False)
            annotated     = results[0].plot()
            annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

            FRAME_WINDOW.image(annotated_rgb, use_container_width=True)

            boxes = results[0].boxes
            if len(boxes) > 0:
                detections = []
                for box in boxes:
                    class_id   = int(box.cls[0])
                    class_name = model.names[class_id]
                    conf_score = float(box.conf[0])
                    detections.append(f"{class_name} ({conf_score:.0%})")

                status_text.warning(f"🔍 Detected: {', '.join(detections)}")
            else:
                status_text.info("👀 Scanning for diseases...")

        cap.release()
    else:
        st.info("Toggle the switch above to start your webcam")